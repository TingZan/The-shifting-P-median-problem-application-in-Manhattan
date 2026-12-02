import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
from sklearn.cluster import KMeans

# ==========================================
# 1. 算例参数初始化 (严格对齐 RHH 的双高峰设定)
# ==========================================
n = 300        
P = 3          
L = 24         
M_shifts = 10  

np.random.seed(42)
coords = np.random.rand(n, 2) * 10
delta = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        delta[i, j] = np.linalg.norm(coords[i] - coords[j])

base_rates = np.random.uniform(0.5, 3.0, n) 
lambda_rate = np.zeros((n, L))
for l in range(L):
    hour = l % 24
    if 7 <= hour <= 9:
        seasonality = 1.5  # 早高峰
    elif 17 <= hour <= 20:
        seasonality = 5.0  # 晚高峰
    else:
        seasonality = 0.5  # 平峰期
    for i in range(n):
        lambda_rate[i, l] = base_rates[i] * seasonality

# ==========================================
# 2. 核心步骤 A：基于地理坐标的 K-Means 聚类
# ==========================================
print("\n" + "="*65)
print(f"Starting Spatial Partitioning Heuristic on {n} Nodes...")
print("Step A: Running K-Means to divide the city into 3 zones.")
print("="*65)

# 将 300 个节点聚类为 P=3 个片区
kmeans = KMeans(n_clusters=P, random_state=42, n_init=10).fit(coords)
cluster_labels = kmeans.labels_

# ==========================================
# 3. 核心步骤 B：分而治之 (独立求解每个片区)
# ==========================================
start_time = time.time()
total_heuristic_cost = 0.0

for p in range(P):
    # 提取属于当前片区 p 的所有节点索引
    zone_nodes = np.where(cluster_labels == p)[0]
    n_k = len(zone_nodes)
    
    print(f"--- Solving Zone {p} (Contains {n_k} demand nodes) ---")
    
    # 为当前片区建立独立模型
    m_k = gp.Model(f"Zone_{p}")
    m_k.setParam('OutputFlag', 0) # 保持输出清爽
    m_k.setParam('TimeLimit', 600)
    
    # --- 变量定义 (极度降维) ---
    # 仅在当前片区内分配 1 辆救护车
    x = m_k.addVars(zone_nodes, L, vtype=GRB.BINARY, name="x")
    z = m_k.addVars(zone_nodes, zone_nodes, L, vtype=GRB.CONTINUOUS, name="z")
    y = m_k.addVars(L-1, vtype=GRB.BINARY, name="y")
    
    # --- 目标函数 (局部最优) ---
    obj = gp.quicksum(lambda_rate[i, l] * delta[i, j] * z[i, j, l] 
                      for i in zone_nodes for j in zone_nodes for l in range(L))
    m_k.setObjective(obj, GRB.MINIMIZE)
    
    # --- 物理约束 ---
    # 1. 车辆始终存在于片区内
    m_k.addConstrs((x.sum('*', l) == 1 for l in range(L)))
    
    # 2. 需求必须被片区内的这辆车满足
    m_k.addConstrs((z.sum(i, '*', l) == 1 for i in zone_nodes for l in range(L)))
    for i in zone_nodes:
        for j in zone_nodes:
            for l in range(L):
                m_k.addConstr(z[i, j, l] <= x[j, l])
                
    # 3. 移动线性化与预算约束 (这辆车拥有完整的 M_shifts 预算)
    for l in range(L-1):
        for j in zone_nodes:
            m_k.addConstr(x[j, l] - x[j, l+1] <= y[l])
            m_k.addConstr(x[j, l+1] - x[j, l] <= y[l])
            
    m_k.addConstr(y.sum('*') <= M_shifts)
    
    # --- 求解局部模型 ---
    m_k.optimize()
    
    if m_k.status == GRB.OPTIMAL:
        print(f"    Zone {p} Solved! Cost: {m_k.objVal:.2f} | Relocations used: {sum(y[l].x for l in range(L-1)):.0f}/{M_shifts}")
        total_heuristic_cost += m_k.objVal
    else:
        print(f"    Zone {p} Failed to solve optimally.")

end_time = time.time()

print("\n" + "="*65)
print("[Spatial Partitioning Heuristic Finished]")
print(f"Total CPU Time: {end_time - start_time:.2f} seconds")
print(f"Total Aggregated Cost (Upper Bound): {total_heuristic_cost:.2f}")
print("="*65)