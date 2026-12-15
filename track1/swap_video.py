"""Optional MP4 replay for evaluate_swap. All overlays are added after rendering."""
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from track1.arm_spec import CUBE_HALF


class SwapVideo:
    def __init__(self, path, seed):
        self.seed = seed
        self.file = av.open(str(path), mode="w")
        self.stream = self.file.add_stream("libx264", rate=30)
        self.stream.width, self.stream.height = 640, 590
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "17"}
        self.heading = ImageFont.load_default(size=21)
        self.detail = ImageFont.load_default(size=15)
        self.first = True

    def _write(self, frame, repeat=1):
        for _ in range(repeat):
            for packet in self.stream.encode(av.VideoFrame.from_image(frame)):
                self.file.mux(packet)

    def __call__(self, env, policy, phase, result=None):
        frame = Image.new("RGB", (640, 590), "#142133")
        frame.paste(Image.fromarray(env.render()), (0, 62))
        draw = ImageDraw.Draw(frame)
        title = "Clear the workspace"
        detail = "Remember both start positions from the front camera"
        if policy.events:
            event = policy.events[-1]
            side = event["side"].capitalize()
            action = ["Stage red", "Green to red's start", "Red to green's start", "Correct placement"]
            title = f"{len(policy.events):02}    {action[len(policy.events)-1]}"
            detail = f"{side} arm   /   {phase.split('_', 1)[1].capitalize()}     |     Rings show the stored goals"
        if result:
            title = "Swap successful" if result["success"] else "Swap incomplete"
            r, g = (result["error_mm"][c] for c in ("red", "green"))
            detail = f"Final center errors     Red  {r:.1f} mm      Green  {g:.1f} mm      Target  <= 10 mm"
        for original, xy in policy.starts.items():
            loc = policy.locator
            u, v = loc._project(np.array([[*xy, CUBE_HALF]]), loc.intrinsics,
                                loc.world_to_camera)[0]
            v += 62
            color = "#ff5e57" if original == "green" else "#16d899"
            for radius, outline, width in ((20, "#172734", 4), (19, color, 2)):
                draw.ellipse((u-radius, v-radius, u+radius, v+radius), outline=outline, width=width)
        draw.text((18, 7), title, font=self.heading, fill="white")
        draw.text((18, 35), detail, font=self.detail, fill="#bcd7e9")
        draw.text((18, 558), f"SO-101    /    SIMULATION     +     Seed {self.seed}",
                  font=self.detail, fill="#92ccea")
        draw.text((620, 558), f"{env.steps/30:.1f} s     /     3x playback",
                  anchor="ra", font=self.detail, fill="white")
        self._write(frame, 70 if result else 30 if self.first else 1)
        self.first = False

    def close(self):
        for packet in self.stream.encode():
            self.file.mux(packet)
        self.file.close()
