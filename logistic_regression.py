# -*- coding: utf-8 -*-
# 手写逻辑回归（参照 PPT【例8.4】）
# 函数 1～4 与实验八相同，可以直接使用实验八中写好的代码
import numpy as np


# 函数1：定义 Sigmoid 函数
# 输入：z，一个数或 numpy 数组
# 输出：与 z 形状相同的结果，取值在 0～1 之间
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# 函数2：定义对数损失函数
# 输入：h，sigmoid 的结果，形状 (m,)；y，真实标签，形状 (m,)
# 输出：损失值（一个数）
def loss(h, y):
    m = len(y)
    cost = -y * np.log(h) - (1 - y) * np.log(1 - h)
    return np.sum(cost) / m


# 函数3：用矩阵计算梯度
# 输入：X，第一列全为 1 的特征矩阵，形状 (m, 3)；h，形状 (m,)；y，形状 (m,)
# 输出：梯度，形状 (3,)
def gradient(X, h, y):
    m = len(y)
    return np.dot(X.T, h - y) / m


# 函数4：逻辑回归过程
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；lr，学习率；num_iter，最多迭代轮数；threshold，收敛阈值
# 输出：loss_list，每一轮的损失；w，训练好的参数 [w0, w1, w2]
def Logistic_Regression(x, y, lr, num_iter, threshold):
    m = len(y)
    # ① 特征矩阵前加一列 1，参数初始化为 0
    X = np.concatenate((np.ones((m, 1)), x), axis=1)
    w = np.zeros(X.shape[1])
    loss_list = []

    for i in range(num_iter):
        # ② 计算 h
        z = np.dot(X, w)
        h = sigmoid(z)
        # ③ 计算梯度
        g = gradient(X, h, y)
        # ④ 更新参数
        w = w - lr * g
        # ⑤ 用更新后的 w 重新算 h，计算损失
        h = sigmoid(np.dot(X, w))
        loss_list.append(loss(h, y))
        # ⑥ 相邻两轮损失之差小于阈值则收敛
        if i > 0 and abs(loss_list[-1] - loss_list[-2]) < threshold:
            break

    return loss_list, w


# 函数5：用训练好的参数 w 预测类别
# 输入：x，特征，形状 (m, 2)（不含 1 那一列）；w，参数 [w0, w1, w2]
# 输出：预测的类别，numpy 数组，形状 (m,)，疲劳概率 >= 0.5 为 1，否则为 0
def predict(x, w):
    m = len(x)
    # 特征前面补一列 1，与训练时的 w 对应
    X = np.concatenate((np.ones((m, 1)), x), axis=1)
    # 算出每名司机的疲劳概率
    h = sigmoid(np.dot(X, w))
    # 概率 >= 0.5 判为疲劳（1），否则为不疲劳（0）
    return (h >= 0.5).astype(int)
