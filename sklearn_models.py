# -*- coding: utf-8 -*-
# 调用 sklearn 的线性判别分析和感知器
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Perceptron


# 函数6：训练线性判别分析模型
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)
# 输出：训练好的 LinearDiscriminantAnalysis 模型
def train_lda(x, y):
    model = LinearDiscriminantAnalysis()   # 默认参数
    model.fit(x, y)                        # 用训练集训练
    return model


# 函数7：训练感知器模型
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；random_state，随机数种子
# 输出：训练好的 Perceptron 模型
def train_perceptron(x, y, random_state):
    model = Perceptron(random_state=random_state)   # 除种子外都用默认参数
    model.fit(x, y)
    return model


# 函数8：从训练好的模型中取出分类线的参数
# 输入：model，函数 6 或函数 7 训练好的模型
# 输出：numpy 数组 [w0, w1, w2]，w0 是截距，w1、w2 是两个特征的系数
def get_line(model):
    # intercept_ 是截距 w0，形状 (1,)，取出其中的数
    w0 = np.ravel(model.intercept_)[0]
    # coef_ 是权值 w1、w2，形状 (1, 2)，取出第一行
    w1, w2 = model.coef_[0]
    return np.array([w0, w1, w2])
