"""Build a self-contained Chinese experiment page from the compact run summaries."""
import csv
from pathlib import Path
import json
from statistics import median

root = Path(__file__).resolve().parent
stats = json.loads((root/"frozen.json").read_text())
rows = list(csv.DictReader((root/"frozen.csv").open()))
grip = list(csv.DictReader((root/"grip.csv").open()))
labels = {"standard": "标准摆放", "random15": "独立旋转 ±15°", "limit048": "0.48 N·m", "limit032": "0.32 N·m"}
main = stats["standard"]
head = f'{main[1]["passed"]} / {main[1]["total"]}'
compact = {k:[[int(r["seed"]),int(r["old_pass"]),int(r["new_pass"]),float(r["old_mm"]),float(r["new_mm"]),int(r["new_steps"]),r["new_last"]] for r in rows if r["group"]==k] for k in stats}
bars = []
for key, pair in stats.items():
    n = pair[0]["total"]
    chart = []
    for i, s in enumerate(pair):
        pct = 100*s["passed"]/n
        chart.append(f'<div class="bar"><span>{["原版","新版"][i]}</span><div><i class="v{i}" style="width:{pct}%"></i></div><b>{s["passed"]}/{n} · {pct:.1f}%</b></div>')
    bars.append(f'<article><h3>{labels[key]}</h3>{"".join(chart)}</article>')
groups = [[r for r in grip if r["new"]==str(j)] for j in (0,1)]
angles = [median(float(r["lift_tilt_deg"]) for r in g) for g in groups]
combined = max(s[1]["max_steps"] for s in stats.values())/30
camera = list(csv.DictReader((root/"camera.csv").open()))
camera_rows = "".join(
    f'<tr><td>({r["dx"]}, {r["dy"]})</td><td>{r["off"]}/{r["n"]}</td>'
    f'<td>{r["on"]}/{r["n"]}</td><td>{float(r["on_median_mm"]):.2f} mm</td></tr>'
    for r in camera)
page = """<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stack · 抓放实验记录</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f4ec;color:#153d39;font:16px/1.68 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:38px 5vw 76px}header{border-top:6px solid;padding-top:18px}
small,button,.bar,big{font-variant-numeric:tabular-nums}small{letter-spacing:.13em}h1{font-size:clamp(32px,5vw,60px);line-height:1.13;margin:32px 0 16px}
h2{font-size:24px;margin:0 0 14px}h3{margin:0 0 12px}p{max-width:49em}section{border-top:1px solid #b5c6bc;padding-top:23px;margin-top:36px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));gap:27px 42px}
.bar{display:grid;grid-template-columns:35px 1fr 130px;align-items:center;gap:8px;font-size:14px;margin:6px 0}
.bar div{background:#e3e3d8}.bar i{display:block;height:15px}.bar b{text-align:right}.v0{background:#9eaaa6}.v1{background:#00796d}
big{display:block;color:#00796d;font-size:clamp(42px,8vw,80px);line-height:1.12;font-weight:750;letter-spacing:-.04em}
a{color:#00695b}button,select{padding:7px 12px;background:transparent;border:1px solid #65837b;color:inherit;font:inherit;border-radius:4px}
button{cursor:pointer;margin:3px}button[aria-pressed=true]{background:#153d39;color:#fff}#chart{display:grid;grid-template-columns:repeat(auto-fit,minmax(15px,1fr));gap:3px;margin:18px 0}
#chart button{padding:0;border:none;border-radius:2px;aspect-ratio:1;margin:0}#chart button:hover,#chart button:focus{outline:2px solid #171e20;outline-offset:1px}
.same{background:#b4d8ca}.gain{background:#087a68}.lost{background:#b64126}.miss{background:#e0a55a}
.legend i{display:inline-block;width:12px;height:12px;margin:0 4px 0 8px}.legend{font-size:14px}
#detail{padding:12px;background:#fffdf7;min-height:55px}footer{margin-top:35px;font-size:14px}strong{color:#005f54}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:8px 4px;text-align:right;border-bottom:1px solid #c2cec8}td:first-child,th:first-child{text-align:left}
</style><main><header><small>SO-101　 /　 TRACK 1　 /　 2026.12.13</small>
<h1>红块落下后，能否稳稳叠住？</h1>
<p>同组两版使用相同起点。以动作序列结束时的状态评分，不用中途短暂成功代替最终结果，方块的水平中心误差须在 4 毫米以内，同时检查接触、高度、倾斜和稳定性。</p>
""" + f'<big>{head}</big><p>新版标准摆放仿真通过数。原版为 {main[0]["passed"]} 次。真实示教用于离线分析和动作时序校准，尚未上机验证。</p></header>' + """
<section><h2>四组配对测试</h2><div class="grid">""" + "".join(bars) + f"""</div>
<p>标准组使用 0.64 N·m。旋转组在相同力矩下分别随机旋转红块和绿块。后两组只降低仿真夹爪力矩。四组中新版最长动作序列折算为 {combined:.1f} 秒，未计相机、计算和通信延迟。</p></section>
<section><h2>逐个起点检查</h2><div id="controls"></div><div id="chart"></div>
<div class="legend"><i class="same"></i>两版成功　<i class="gain"></i>新版恢复　<i class="lost"></i>新版回退　<i class="miss"></i>两版失败</div>
<p id="counts"></p><div id="detail" aria-live="polite"></div></section>
<section><h2>还差几毫米</h2>
<p>标准组的水平误差中位数从 2.54 毫米降至 0.81 毫米。新版 500 次都完成了撤离，其中 10 次超过 4 毫米，最大 6.06 毫米。视觉复检在 9 次失败中无法确定是否需要重抓，另一次发现偏移但没有执行重抓。早期试验中，强行重抓曾把已放稳的方块碰落。</p>
<p>旋转组有一次达到稳定得分条件，但抬爪时提前结束。若额外要求完成撤离，成绩为 294/300。另有一次在闭爪前中止，四次放偏。</p></section>
<section><h2>前视相机偏移时</h2><p>在另一批 100 个起点上，仅改变控制器读取的前视主点。下表比较新版策略关闭和打开腕部校正的效果。四行共用起点。开启后最长 671 步，按 30 Hz 折算约 22.4 秒，未计额外延迟。这个选项默认关闭，尚未验证腕部相机自身也有偏差的情况。</p>
<table><thead><tr><th>主点偏移 / 像素</th><th>关闭</th><th>开启</th><th>开启后误差中位数</th></tr></thead><tbody>{camera_rows}</tbody></table></section>
<section><h2>改动落在三个动作上</h2>
<div class="grid"><article><h3>先估计朝向</h3>从前视图拟合红块轮廓，忽略离群边缘。接近时用腕部与前视图反复核对中心，让夹爪和方块侧面平行。</article>
<article><h3>抬升前调整抓取高度</h3>夹爪参考点从 16 毫米提高至 28 毫米。标准组前 100 个起点里，进入抬升阶段的样例分别有 {len(groups[0])} 和 {len(groups[1])} 个，抬升末端中位倾角从 {angles[0]:.2f}° 变为 {angles[1]:.2f}°。</article>
<article><h3>支撑确认后再松爪</h3>缩小腕关节预留角度，靠近底座时保留下降空间。从 380 次视觉复检拟合松爪偏移。确认支撑后等待 9 帧，让方块稳定。</article>
<article><h3>真机数据的边界</h3>100 条真实示教中有 98 条能识别完整夹放阶段。按轨迹划分后，79 条参与标定，19 条用于回放。离线预测在抓取前改善了 19 条轨迹的关节误差，放置前只改善了 13 条。控制器只采用示教标定的等待时间，没有直接执行模型预测。</article></div></section>
<p>以上仿真使用 H20 上独立实现的对应实验版本。本地整理后的代码通过了离线测试，尚未整套重跑仿真。截图中的约 45 秒是助教计划调整的时间，实际接口待确认。</p>
<footer><a href="camera.csv">标定测试</a>　<a href="release.csv">视觉拟合数据</a>　<a href="frozen.csv">逐例结果</a>　<a href="grip.csv">抬升诊断</a>　<a href="replay.json">逐条回放</a>　<a href="real-data.md">示教处理说明</a>　<a href="README.md">复现实验</a></footer></main>
<script>
const data={json.dumps(compact,separators=(',',':'))}, labels={json.dumps(labels,ensure_ascii=False)};
""" + """
const el=id=>document.getElementById(id);
function choose(key){
 for(const b of el('controls').children)b.setAttribute('aria-pressed',b.dataset.key===key);
 el('chart').replaceChildren();
 let gain=0,lost=0,miss=0,first;
 for(const [seed,a,b,x,y,steps,last] of data[key]){
  const item=document.createElement('button');
  item.className=a?(b?'same':'lost'):(b?'gain':'miss');
  gain+=!a&&b; lost+=a&&!b; miss+=!a&&!b;
  const describe=()=>el('detail').textContent='起点 '+seed+'　原版 '+(a?'通过':'失败')+' · '+x.toFixed(2)+' mm　→　新版 '+(b?'通过':'失败')+' · '+y.toFixed(2)+' mm　|　'+steps+' 步 · '+last;
  item.setAttribute('aria-label','查看起点 '+seed);
  item.onfocus=item.onmouseenter=item.onclick=describe;
  if(!first&&!b)first=describe;
  el('chart').append(item);
 }
 el('counts').textContent='恢复 '+gain+' 次　回退 '+lost+' 次　两版均失败 '+miss+' 次。点选方格查看详情。';
 (first||el('chart').firstChild.onclick)();
}
for(const [key,name] of Object.entries(labels)){const btn=document.createElement('button');btn.dataset.key=key;btn.textContent=name;btn.onclick=()=>choose(key);el('controls').append(btn)}
choose('standard');
</script></html>"""
(root/"results.html").write_text(page)
