# Booster Champion 3v3 机器人足球

Booster Studio 的三机器人足球 Agent。两名外场球员按到球时间分配抢球与接应职责，门将出击时由外场补位。当前控制内核使用 C++17，角色分配与行为树使用 Python 和 py_trees。移植基于第十五轮 v2t，原参赛版本为 0.1.48。主页的 15 秒片段来自较早的预选版本 E。画面中红方 Alain 在比赛钟约 06:38 时打破 1–1 平局，最终以 2–1 战胜 Booster AI。

[角色分配](src/play/competitive.py) · [战术决策](src/tactics/competitive.py) · [离线决策测试](tests/)

## 构建与验证

[C++ 运动控制](native/control.cpp) 计算球场与机体坐标变换、前进速度、偏航率、障碍绕行点及近邻避让偏置，并处理踢球距离的进入和延迟退出。Python 每个控制周期送入位姿和障碍物，将计算结果交给赛事 SDK。抢球、接应和门将补位由行为树决定。

在仓库根目录用 CMake 和 C++17 编译器构建。请使用与运行环境匹配的操作系统和处理器架构，生成的动态库位于 `src/tactics/`，部署时须连同该目录打包。Linux x86-64 和 Jetson ARM64 各自需要对应的构建。

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cmake --install build --config Release --prefix .
~~~

~~~sh
python -m pip install -r requirements-dev.txt
python -m pytest
~~~

完整场上仿真依赖 Booster Studio 的 Agent Runtime。第十轮 72 场本地自然终场用于筛选与验证；移植后原有 145 个离线用例全部通过，另有一项针对近共线障碍物的回归测试。在 6,000 个固定种子控制周期中，与原版逐项比较指令类型、决策原因、前向及偏航速度，速度分量最大绝对差约为 1.11 × 10⁻¹⁶。工程沿用随源码提供的 [Apache 2.0 许可证](LICENSE)。

[项目主页与视频](https://hertahikaru15552-collab.github.io/projects/booster-3v3-soccer/)
