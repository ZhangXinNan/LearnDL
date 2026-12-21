
《深度学习之模型优化：核心算法与案例实践》
____

```bash
conda create -n py312_torch214 python=3.12

conda activate py312_torch214

pip install torch==2.14.1 torchvision==0.29.1


pip install torch-summary
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
# 这就是 torchstat 停更带来的问题：它内部调用了 df.append，而 pandas 2.0 已经删掉了这个方法。我建议直接换成 thop（pip install thop）
# pip install torchstat

pip install thop
```





