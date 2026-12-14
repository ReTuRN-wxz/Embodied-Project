# Stack V2 现场速查

**只运行右臂 Stack，勾选 Normalized。** 使用课程 Linux 真机环境。策略无需 SAPIEN。先确认现场允许保存数据，允许录像时才加 `--video`。不改官方控制台。整个流程从本项目根目录运行。

## 到场前准备

1. 带好本项目、解压的课程 V2、课程 so101.urdf、适用于现场的相机 JSON。优先用实验室已经配好的 LeRobot / Feetech 环境。还需要 NumPy、SciPy、PyAV、Pillow、Tk 和 OpenCV。不要临场下载训练集。
2. **缺相机标定就不能启动策略。** 向助教提前确认相机内参、畸变、腕部安装和右臂基座相对于前视相机的位置。见[标定说明](index.html)。有内参和桌面对应点时，可执行下面第一条生成文件。已有现场标定文件可跳过第一条。不要用离线测试生成的合成参数。
3. 将下列路径改成实验室机器上的实际文件。配置只需在那台电脑上做一次。修改相机参数后重新执行 ready。

```bash
PYTHONPATH=. python worklog/stack-v2/fit_camera.py measurements.json camera.json
python stack_lab.py setup /path/to/robot_console /path/to/camera.json --urdf /path/to/so101.urdf
python stack_lab.py ready --video
```

setup 和 ready 不连接硬件。显示 Missing 时先处理依赖。预检能查策略加载、配置、编码器和剩余空间，不能验证物理标定、相机方向和端口。录像测试机不支持 libx264 时可去掉 --video，仅记数值。

## 到场开跑

```bash
python stack_lab.py start --video
```

- 启动只打开官方界面，不自动发运动指令。另开浏览器，粘贴终端输出的 Live 文件地址。每秒刷新，显示最近阶段、夹爪开度、位置估计、推理耗时及丢帧。请以官方界面为准。
- 选 **Stack → Normalized**。和助教核对右臂串口与校准 ID、前视和右腕画面、工作区及急停。按现场流程 Reset，再点 **Check readiness**。检查只验证第一步，不代表整段可行。画面、方向、夹爪开度或初始位置不对就停下排查。
- 确认后点 **Run policy**。只给 Stack Run 建实验目录，Check 不计次。异常时按官方 Esc 或 Emergency Stop 停止新指令并联系助教。策略完成后保持目标，官方控制台最长运行 45 秒。
- 终端出现 Stack saved 后再核对结果。另开终端执行以下命令，把 episode_实际目录名换成 list 显示的完整名称。未标注默认为 unreviewed。人工结果可选 pass、fail、skip，最后一个参数可写原因。

```bash
python stack_lab.py list
python stack_lab.py mark episode_实际目录名 fail "搬运时滑落"
python stack_lab.py verify
```

## 离场前留两分钟

正常关闭控制台并等终端退出。verify 会逐帧解码已录视频，核对两路时间戳、状态条数和未完成目录。查看 dropped 和 status。编码失败时保留数值记录。根据课程许可，复制整个 **runs/stack-lab/** 至指定存储，不要推送到 GitHub。

| 文件 | 内容 |
|---|---|
| official/ | V2 原始会话日志，含端口、标定 ID 和发送指令 |
| live.html / summary.csv | 本地监视页和人工标记汇总 |
| episode_*/front.mp4、wrist.mp4 | 开启录像时保存的策略输入画面，非独立相机原始采集流 |
| states.csv / actions.csv | 关节实测及策略原始目标，前五项为归一化单位，末项为夹爪百分比 |
| perception.csv | 本次观测索引、时间、阶段、最近的抓取及目标 XY（米）、主点修正、视频毫秒时间戳 |
| events.jsonl | 官方事件及策略快照，实际下发看 command_sent，不要把 actions.csv 当作已执行动作 |
| calibration.json / config.json / result.json | 标定、运行参数、最终阶段和人工结论 |

时间戳取策略接收观测时刻，不是硬件曝光时间。视频队列满时两路成对跳帧，保留状态。画框是原始图像的颜色区域，视觉复检是重抓前的估计，最终成败以人工观察为准。
