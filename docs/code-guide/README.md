# 中文代码学习材料

用浏览器打开 [site/index.html](site/index.html)，可以直接离线使用。请保留整个 `site/` 目录，网页依赖同目录的 CSS 和 JavaScript 文件，无需安装前端依赖。

网页包含 16 个模块导读、带行号的源码快照、8 步控制循环、可调带宽与未来分支的因果参考实验、112 维 QP 分解、仓库存档指标解读、18 个术语和 6 道自测题。阅读勾选保存在当前浏览器；浏览器禁用本地存储时仍可阅读。

- [guide.md](guide.md)：功能地图、入口、学习路线、时序图、仿真与部署区别、测试覆盖范围。
- [dds.md](dds.md)：安装 Conda 环境、DDS 双终端启动、真机入口和外部仿真兼容。
- [servo.md](servo.md)：纯位置输出（`--servo`）的三个前提、一次倒地复盘、日志排查表和真机首跑清单。
- [control.md](control.md)：参考生成、估计器、APA、WBC 约束和执行器映射，包含算法图及量纲。
- [site/index.html](site/index.html)：交互图文页面；可通过左下角按钮打印或保存 PDF。打印导读时，模块详解输出当前选中模块。

先读 `runner` 与 `pipeline`，再看 `streams → reference → observation → wbc → plant → metrics`。页面内打开源码会定位对应行，按 Esc 可关闭。

## 更新源码快照

在仓库根目录运行（仅需 Python 标准库）：

```bash
python3 docs/code-guide/build_snapshot.py
```

脚本打包当前工作区中的 Python 源码、测试、入口脚本、README、项目配置和已存因果基线到 `site/snapshot.js`，不执行机器人控制，也不修改实验数据。版本标签记录 Git HEAD；未提交修改也会纳入快照。解释文字对应 `de44423`，代码更新后需要人工复核 `content.js` 与两份 Markdown，刷新快照不会自动改写解释。

因果参考实验是单轴教学模型，不是 MuJoCo 仿真。页面指标来自已有 `results/pico_stand_causal.json`，没有重新运行全量评估。业务控制代码保持原样。

## 已完成的验证

使用 Chrome 无界面浏览器验证了 `file://` 离线加载、源码弹窗、模块搜索、逐步流程、未来分支切换前的前缀一致、时间轴、QP 变量选择、自测反馈、阅读进度保存，以及 390 px 手机布局。另检查源码引用存在且行号有效，JavaScript 语法通过。

上文网页浏览器检查对应最初的代码导读。DDS 的仿真排查和真机验证状态见 [DDS 使用指南](dds.md)。
