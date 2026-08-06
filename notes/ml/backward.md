# 反向传播笔记

# 1. 神经网络训练的核心目标

神经网络训练本质是一个优化问题：

\[
\boxed{
\min_{\theta}L(\theta)
}
\]


其中：

- \(\theta\)：模型参数（权重、偏置）
- \(L(\theta)\)：损失函数（Loss）


训练目标：

> 找到一组参数，使模型输出误差最小。

---

# 2. Loss（损失函数）是什么？

Loss 用于衡量：

\[
\boxed{
\text{模型预测结果与目标结果之间的差距}
}
\]


Loss 越大：

表示：

\[
\text{模型误差越大}
\]


Loss 越小：

表示：

\[
\text{模型预测越接近目标}
\]


训练目标：

\[
\boxed{
L\rightarrow0
}
\]

---

# 3. 知识蒸馏中的 Loss 示例

在知识蒸馏（KD）中：

Teacher 输出：

\[
\pi_T
\]


Student 输出：

\[
\pi_S
\]


通过 KL 散度衡量两者差距：

\[
L_{KD}
=
KL(\pi_T||\pi_S)
\]


展开：

\[
L_{KD}
=
\sum_i
\pi_T(i)
\log
\frac{
\pi_T(i)
}
{
\pi_S(i)
}
\]


含义：

\[
\boxed{
L_{KD}
越小
\Rightarrow
Student策略越接近Teacher
}
\]


---

# 4. 梯度（Gradient）是什么？

梯度：

\[
\boxed{
\nabla_\theta L
=
\frac{\partial L}{\partial\theta}
}
\]


表示：

> Loss 对模型参数变化的敏感程度。


简单理解：

如果参数变化一点：

\[
\theta+\Delta\theta
\]


梯度告诉我们：

Loss 会增加还是减少。


---

# 5. 梯度方向代表什么？

梯度：

\[
\nabla L
\]


表示：

\[
\boxed{
Loss增加最快的方向
}
\]


注意：

梯度不是下降方向。


而是：

梯度方向

↓

Loss增加最快

因此：

\[
-\nabla L
\]


表示：

\[
\boxed{
Loss下降最快方向
}
\]


---

# 6. 反向传播（Backpropagation）是什么？

反向传播的作用：

\[
\boxed{
计算Loss对于网络参数的梯度
}
\]


即：

\[
\nabla_\theta L
=
\frac{\partial L}{\partial\theta}
\]


它回答：

> 每一个参数应该如何调整，才能降低Loss。


---

# 7. 前向传播与反向传播流程


## 7.1 前向传播


过程：

输入 x

↓

网络参数 θ

↓

模型输出 y

↓

计算 Loss

数学：

\[
y=f_\theta(x)
\]


计算：

\[
L(y,y_{target})
\]


---

## 7.2 反向传播


从Loss开始反向计算：

\[
L
\rightarrow
\theta
\]


得到：

\[
\boxed{
\nabla_\theta L
}
\]


过程：

Loss

↓

输出层梯度

↓

隐藏层梯度

↓

参数梯度

---

# 8. 为什么反向传播之后要梯度下降？

反向传播得到：

\[
\nabla L
\]


但是：

\[
\nabla L
\]


表示：

\[
\boxed{
Loss上升方向
}
\]


如果直接沿梯度更新：

\[
\theta
\leftarrow
\theta+\eta\nabla L
\]


那么：

\[
Loss\uparrow
\]


模型会变差。


因此必须沿相反方向更新：

\[
\boxed{
\theta
\leftarrow
\theta-\eta\nabla L
}
\]


---

# 9. 梯度下降数学推导


假设参数移动：

\[
\Delta\theta
\]


根据泰勒展开：

\[
L(\theta+\Delta\theta)
\approx
L(\theta)
+
\nabla L^T\Delta\theta
\]


---

## 9.1 沿梯度方向移动


令：

\[
\Delta\theta
=
+\eta\nabla L
\]


得到：

\[
\Delta L
=
\nabla L^T(\eta\nabla L)
\]


即：

\[
\Delta L
=
\eta||\nabla L||^2
\]


因为：

\[
||\nabla L||^2>0
\]


所以：

\[
\boxed{
Loss增加
}
\]


---

## 9.2 沿负梯度方向移动


令：

\[
\Delta\theta
=
-\eta\nabla L
\]


得到：

\[
\Delta L
=
-\eta||\nabla L||^2
\]


所以：

\[
\boxed{
Loss下降
}
\]


因此：

\[
\boxed{
\theta
\leftarrow
\theta-\eta\nabla L
}
\]


---

# 10. 梯度正负如何理解？


## 一维情况


梯度：

\[
\frac{dL}{d\theta}>0
\]


表示：

\[
\theta增加
\Rightarrow
Loss增加
\]


因此：

\[
\theta_{new}
=
\theta-\eta(正数)
\]


参数减小。


---

如果：

\[
\frac{dL}{d\theta}<0
\]


表示：

\[
\theta增加
\Rightarrow
Loss下降
\]


更新：

\[
\theta_{new}
=
\theta-\eta(负数)
\]


等价：

\[
\theta+\eta|梯度|
\]


参数增加。


---

# 11. 常见误区


错误理解：

> 梯度为负，所以沿梯度方向Loss下降。


错误。


正确：

\[
\boxed{
梯度永远表示Loss增加方向
}
\]


即：

\[
\nabla L
\]

无论正负，都是上升方向。


下降方向：

\[
\boxed{
-\nabla L
}
\]

---

# 16. 最终核心总结


## Loss

\[
\boxed{
L
=
衡量模型错误程度
}
\]


---

## 梯度

\[
\boxed{
\nabla L
=
Loss增加方向
}
\]


---

## 负梯度

\[
\boxed{
-\nabla L
=
Loss下降方向
}
\]


---

## 反向传播

\[
\boxed{
计算梯度
}
\]


---

## 梯度下降

\[
\boxed{
\theta
\leftarrow
\theta-\eta\nabla L
}
\]

