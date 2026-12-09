# -*- coding: utf-8 -*-
# 画图（只画图，不调用 plt.show()）
import numpy as np
from matplotlib import pyplot as plt


# 函数9：画迭代轮数与损失函数的关系图（与实验八相同）
# 输入：loss_list，Logistic_Regression() 返回的损失列表
# 输出：无
def draw_loss(loss_list):
    # 注意：外层已经 plt.figure()，这里只在当前图上画，不再新建 figure
    plt.plot(range(1, len(loss_list) + 1), loss_list, color='#245bdb', linewidth=1.5)
    plt.xlabel('迭代轮数')
    plt.ylabel('损失函数值 J(w)')
    plt.grid(alpha=0.3)


# 函数10：画散点和多条分类线
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；
#       w_list，多组参数，每组是 [w0, w1, w2]；label_list，每条分类线的图例文字
# 输出：无
def draw_lines(x, y, w_list, label_list):
    # 先画散点：不疲劳用蓝色圆点，疲劳用红色三角
    not_tired = (y == 0)
    plt.scatter(x[not_tired, 0], x[not_tired, 1], c='blue', marker='o', s=25,
                alpha=0.7, label='不疲劳（y=0）')
    plt.scatter(x[~not_tired, 0], x[~not_tired, 1], c='red', marker='^', s=40,
                alpha=0.7, label='疲劳（y=1）')

    # 再画多条分类线：w0 + w1*x1 + w2*x2 = 0，解出 x2 = -(w0 + w1*x1)/w2
    x1_line = np.linspace(0, 9, 100)
    for w, label in zip(w_list, label_list):
        x2_line = -(w[0] + w[1] * x1_line) / w[2]
        plt.plot(x1_line, x2_line, linewidth=1.5, label=label)

    plt.xlabel('连续驾驶时长 x1（小时）')
    plt.ylabel('昨晚睡眠时长 x2（小时）')
    plt.legend()
    plt.grid(alpha=0.3)
