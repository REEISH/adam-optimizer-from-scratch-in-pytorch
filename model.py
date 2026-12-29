"""
Adam Optimizer from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - moment_estimates
import torch


def moment_estimates(grads, beta1=0.9, beta2=0.999):
    """Moving averages of the gradient (m) and squared gradient (v), and their bias-corrected versions, at every timestep."""
    T = grads.shape[0]
    m_all = torch.zeros_like(grads)
    v_all = torch.zeros_like(grads)
    m_hat_all = torch.zeros_like(grads)
    v_hat_all = torch.zeros_like(grads)
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    for i in range(T):
        t = i + 1
        m = beta1 * m + (1 - beta1) * grads[i]
        v = beta2 * v + (1 - beta2) * (grads[i] ** 2)
        m_all[i] = m
        v_all[i] = v
        m_hat_all[i] = m / (1 - beta1 ** t)
        v_hat_all[i] = v / (1 - beta2 ** t)
    return m_all, v_all, m_hat_all, v_hat_all

# Step 2 - adam_step
import torch


def adam_step(theta, grad, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    """One Adam iteration at timestep t (starting at 1). Returns new (theta, m, v)."""
    m = beta1*m + (1 - beta1)*grad
    v = beta2*v + (1 - beta2)*(grad**2)
    m_hat = m/(1 - beta1**t)
    v_hat = v/(1 - beta2**t)
    theta = theta - lr*m_hat/(torch.sqrt(v_hat) + eps)
    return (theta, m, v)

# Step 3 - effective_steps
import math
import torch


def effective_steps(grads, lr=1e-3, beta1=0.9, beta2=0.999):
    """|Delta_t| = lr * |m_hat / sqrt(v_hat)| at every timestep (eps = 0); 0 where v_hat is 0."""
    T = grads.shape[0]
    steps = torch.zeros_like(grads)
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    for i in range(T):
        t = i + 1
        m = beta1 * m + (1 - beta1) * grads[i]
        v = beta2 * v + (1 - beta2) * (grads[i] ** 2)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        ratio = torch.where(
            v_hat > 0,
            torch.abs(m_hat) / torch.sqrt(v_hat),
            torch.zeros_like(v_hat),
        )
        steps[i] = lr * ratio
    return steps
    


def step_bound(lr, beta1, beta2):
    """The paper's upper bound on |Delta_t|."""
    return lr * max(1.0, (1.0 - beta1) / math.sqrt(1.0 - beta2))

