# Booster Champion 3v3 机器人足球

Booster Studio 的三机器人足球 Agent。两名外场球员按到球时间分配抢球与接应职责，门将出击时由外场补位。策略使用 Python 和 py_trees。本仓库对应第十五轮 v2t 源码，版本 0.1.48。主页录像来自较早的预选版本 E，参赛队 Alain 在该场以 2–1 获胜。

[角色分配](src/play/competitive.py) · [战术决策](src/tactics/competitive.py) · [离线决策测试](tests/)

~~~sh
python -m pip install -r requirements-dev.txt
python -m pytest
~~~

完整场上仿真依赖 Booster Studio 的 Agent Runtime。第十轮 72 场本地自然终场用于筛选与验证；第十五轮通过 145 个离线用例。工程沿用随源码提供的 [Apache 2.0 许可证](LICENSE)。

[项目主页与视频](https://hertahikaru15552-collab.github.io/projects/booster-3v3-soccer/)
