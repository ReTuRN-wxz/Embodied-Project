"""Stream synchronized renders to a local H.264 replay. No policy inputs here."""
from functools import lru_cache
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

from .session_plan import SLOTS

BG, WHITE, MINT, QUIET = "#11232c", "#faf8f0", "#90e5bc", "#b3c9ce"


@lru_cache(None)
def font(size, bold):
    for family in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else
                   ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class Replay:
    def __init__(self, folder: Path):
        self.folder = folder
        self.file = av.open(str(folder/"sequence.mp4"), "w")
        self.stream = self.file.add_stream("libx264", rate=20)
        self.stream.width, self.stream.height = 1280, 720
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf":"18", "preset":"veryfast"}
        self.phase = "drop"
        self.label = "26 blocks fall under gravity"
        self.word = self.problem = self.memory = ""
        self.inset = None
        self.count = 0
        self.pairs = []
        self.observer = "left_wrist"
        self.accepted = []
        self.decision = None
        self.pulling = False

    def update(self, env, action, agent, data):
        if action in {"direct","partial_read","recovery"}:
            return
        if action == "decision":
            self.decision = data
            self.pulling = False
            return
        if action in {"pull","separate"}:
            self.pulling = action
            return
        self.phase = action
        if action == "probe":
            self.observer = "right_wrist" if data["holder"]=="left" else "left_wrist"
        if action == "inspect":
            self.observer = "left_wrist"
        self.word = agent.word
        self.memory = list(agent.memory.items())
        if action == "prompt":
            self.problem = ""
            self.decision = None
            self.count += 1
        if action == "accepted":
            self.accepted.append((self.word,agent.answer))
        if agent.answer:
            self.problem = agent.answer if env.digit_task else f"{agent.expression} = {agent.answer}"
        glyph = data.get("glyph","")
        self.label = {
            "scan": "Change the right wrist view" if data.get("retry") else "Survey the pile from both wrists",
            "survey": "Check for matching opposite faces",
            "prompt": f"Read the next word    /    {self.word}",
            "forget": "Clear memory for the next word",
            "inspect": f"Lift {glyph} and show its underside to the left wrist",
            "probe": f"Inspect a candidate with the {data.get('holder')} arm",
            "peek": f"Check the exposed face   /   {data.get('observed') or 'unclear'}",
            "miss": "Release and try a different approach",
            "mismatch": "Paint changed   /   discard this association",
            "uncertain": "Reading uncertain    /    leave memory unchanged",
            "recheck": "Check another wrist angle    /    "+(data.get("observed") or "unclear"),
            "stage": "Check the staging location",
            "learned": f"Pair recorded    /    {glyph} and {data.get('observed')}",
            "read": f"{glyph}  maps to  {data.get('observed','')}",
            "solve": "Compute the answer from observed pairs",
            "relay": "Pass the block through the shared pickup site",
            "turn": "Turn a side face up and check the print",
            "nudge": ("Separate a jammed block" if self.pulling=="separate"
                      else "Draw an outlying block within reach" if self.pulling
                      else "Open a gap in the upper layer"),
            "place": f"Place {glyph} in the {'left' if data.get('dst') == SLOTS[0] else 'right'} slot",
            "uncover": f"Move {glyph} to expose the face below",
            "clear": f"Free the slot occupied by {glyph}",
            "accepted": f"Verified    /    {self.word}    {self.problem}",
            "rejected": "Digital answer rejected" if env.digital else "Physical answer rejected",
            "failed": data.get("error", "Stopped"),
        }[action]
        if self.decision and action in ("scan","probe","uncover","nudge"):
            choice = self.decision["chosen"]
            if action == "scan":
                self.label = f"View {choice['index']+1}    /    Look for unseen faces"
            if action == "uncover":
                self.label = ("Clear a target grasp" if choice["exposes"]
                              else "Move a blocker to inspect the pile below")
            if action == "probe":
                self.label = f"Inspect with the {data['holder']} arm"
            self.label += f"    /    {choice['ticks']/30:.1f} s estimated"
        if action == "survey":
            self.pairs = data["pairs"]
        if action == "survey" and self.pairs:
            self.label = "Matched opposite faces    /    " + "     ".join(
                f"{k} = {v}" for k,v in list(data["memory"].items())[-len(self.pairs):])
        if action == "prompt":
            reuse = list(dict.fromkeys(c for c in self.word if c in agent.memory))
            if reuse:
                self.label = "Reuse from memory    /    " + "   ".join(reuse)
        if action == "clear" and self.accepted:
            last = self.accepted[-1][1]
            keep = [a for a,b in zip(last,agent.answer) if a == b]
            if keep:
                self.label = f"Keep {keep[0]} in place and remove {glyph}"
        if action == "read":
            self.inset = Image.fromarray(env.render_cameras("left_wrist")["left_wrist"])
            self.inset.save(self.folder/f"read_{agent.inspections}.png")
        else:
            self.inset = None
        hold = {"prompt":26,"survey":8 if hasattr(agent,"probes") else 48,
                "peek":12,"learned":18,"read":28,"solve":20,"accepted":44,
                "rejected":25,"failed":30}.get(action)
        if hold:
            self.frame(env, hold)

    def capture(self, env):
        # Display at 6x during manipulation and slow down for the free fall.
        if self.phase == "drop":
            if env.steps <= 38 or env.steps % 9 == 0:
                self.frame(env, 1)
        elif env.steps % 9 == 0:
            self.frame(env, 1)

    def frame(self, env, copies):
        page = Image.new("RGB", (1280,720), BG)
        draw = ImageDraw.Draw(page)

        def text(x, y, label, size=22, color=WHITE, bold=False):
            draw.text((x,y), label, font=font(size,bold), fill=color, anchor="lt")

        def panel(im, x, y, w, h, title):
            page.paste(im.resize((w,h), Image.Resampling.BILINEAR), (x,y))
            draw.rectangle((x,y,x+draw.textlength(title, font=font(15,True))+22,y+30), fill=BG)
            text(x+10,y+7,title,15,WHITE,True)

        text(26,23,"SO-101    /    FOUR DIGITS" if env.digit_task else "SO-101    /    WORD ARITHMETIC",18,MINT,True)
        size = 27
        while size>14 and draw.textlength(self.label,font=font(size,True))>765:
            size -= 1
        text(26,53,self.label,size,WHITE,True)
        text(817,21,"PROMPT",15,QUIET,True)
        text(817,48,self.word or "–",29,WHITE,True)
        text(973,21,"RESULT",15,QUIET,True)
        text(973,48,self.problem or "–",27,MINT,True)
        text(1154,21,"SIM TIME",15,QUIET,True)
        text(1154,50,f"{env.steps/30:.1f} s",22,WHITE,True)
        overview = Image.fromarray(env.overview())
        front = Image.fromarray(env.render())
        # Crop only the recording view, leaving the controller's RGB unchanged.
        close = self.phase in ("solve","place","clear","accepted","rejected")
        main = front if close else overview.crop((58,59,582,452))
        panel(main,24,99,720,540,"OVERHEAD" if close else "BOTH ARMS")
        if self.phase in ("scan","survey"):
            views = env.render_cameras("left_wrist","right_wrist")
            for i,(name,im) in enumerate(views.items()):
                view = Image.fromarray(im)
                if self.phase == "survey":
                    for pair in self.pairs:
                        pts = [tuple(p) for p in pair[name.split("_")[0]]]
                        ImageDraw.Draw(view).line(pts+[pts[0]],fill="#28fff5",width=4)
                panel(view.crop((0,42,640,377)),762,99+276*i,494,264,
                      name.replace("_"," ").upper())
        else:
            top = overview if close else front
            panel(top.crop((0,53,640,395)),762,99,494,264,"BOTH ARMS" if close else "OVERHEAD")
            if close or self.phase in ("drop","prompt"):
                draw.rectangle((762,375,1255,638), fill="#203844")
                text(787,401,"VERIFIED ANSWERS" if env.digital else "PHYSICALLY VERIFIED",17,MINT,True)
                for i,(word,result) in enumerate(self.accepted[:3]):
                    text(787,449+54*i,word,27,WHITE,True)
                    text(1150,449+54*i,result,27,MINT,True)
                if not self.accepted:
                    text(787,452,"Waiting for the first answer",23,QUIET)
            else:
                wrist = self.inset or Image.fromarray(env.render_cameras(self.observer)[self.observer])
                panel(wrist.crop((0,61,640,403)),762,375,494,264,
                      "LEFT WRIST   /   CAPTURED" if self.inset else self.observer.upper().replace("_"," "))
        text(26,668,"MEMORY",17,QUIET,True)
        if not self.memory:
            text(134,664,"No pairs recorded",24,MINT,True)
        else:
            for i,(key,value) in enumerate(self.memory):
                row,col = divmod(i,13)
                y = 664 if len(self.memory)<=13 else 653+row*28
                text(134+61*col,y,key,19,WHITE,True)
                text(154+61*col,y,value,19,MINT,True)
        layout = {"edge":"EDGE LAYOUT", "side":"SIDE VIEW", "loose":"FREE DROP"}
        text(949,667,"SIMULATION   /   " + layout[env.layout],17,QUIET,True)
        if self.phase == "accepted":
            page.save(self.folder/f"verified_{self.count}.png")
        for _ in range(copies):
            video = av.VideoFrame.from_image(page)
            for packet in self.stream.encode(video):
                self.file.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.file.mux(packet)
        self.file.close()
