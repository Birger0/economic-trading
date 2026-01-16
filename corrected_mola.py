import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

class CorrectedMOLA:
    """
    修正的MOLA算法实现，更符合论文逻辑
    """
    def __init__(self, objective_function, population_size=50, iterations=100, 
                 ref=0.4, Rc=200, Np=106, S=1.0, M=0, random_state=None):
        """
        MOLA算法初始化
        
        Parameters:
        -----------
        objective_function : callable
            目标函数，接受参数向量，返回多目标值数组
        population_size : int
            种群大小
        iterations : int
            迭代次数
        ref : float
            全局/局部搜索平衡参数 (0-1)
        Rc : int
            Lichtenberg图案半径
        Np : int
            粒子数量
        S : float
            粘附概率
        M : int
            记忆参数
        random_state : int
            随机种子
        """
        self.objective_function = objective_function
        self.population_size = population_size
        self.iterations = iterations
        self.ref = ref
        self.Rc = Rc
        self.Np = Np
        self.S = S
        self.M = M
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        # 存储Pareto前沿
        self.pareto_front = []
        self.pareto_solutions = []
        
    def create_lichtenberg_pattern(self, Rc, Np, S):
        """
        创建真正的Lichtenberg图案
        
        基于电击穿过程的物理模拟：
        1. 从中心开始
        2. 随机生成候选点
        3. 检查与现有结构的连接性
        4. 根据粘附概率决定是否加入
        """
        # 初始化网格
        grid_size = 2 * Rc
        grid = np.zeros((grid_size, grid_size), dtype=bool)
        center = (Rc, Rc)
        grid[center] = True
        
        # 存储活跃边界点
        active_points = [center]
        pattern_points = [center]
        
        # 生成Lichtenberg图案
        for _ in range(Np):
            if not active_points:
                break
                
            # 随机选择一个活跃点作为起点
            start_point = active_points[np.random.randint(len(active_points))]
            
            # 生成候选点（在活跃点附近）
            for _ in range(10):  # 尝试10次
                # 在活跃点附近随机生成候选点
                dx = np.random.randint(-3, 4)
                dy = np.random.randint(-3, 4)
                candidate = (start_point[0] + dx, start_point[1] + dy)
                
                # 检查边界
                if (0 <= candidate[0] < grid_size and 
                    0 <= candidate[1] < grid_size and 
                    not grid[candidate]):
                    
                    # 检查是否与现有结构相邻
                    if self._is_adjacent_to_pattern(candidate, grid):
                        # 根据粘附概率决定是否加入
                        if np.random.random() < S:
                            grid[candidate] = True
                            pattern_points.append(candidate)
                            active_points.append(candidate)
                            break
            
            # 移除不再活跃的点（周围已满）
            active_points = [p for p in active_points 
                           if self._has_available_neighbors(p, grid)]
        
        return np.array(pattern_points)
    
    def _is_adjacent_to_pattern(self, point, grid):
        """检查点是否与现有图案相邻"""
        x, y = point
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if (0 <= nx < grid.shape[0] and 
                    0 <= ny < grid.shape[1] and 
                    grid[nx, ny]):
                    return True
        return False
    
    def _has_available_neighbors(self, point, grid):
        """检查点是否还有可用的邻居"""
        x, y = point
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if (0 <= nx < grid.shape[0] and 
                    0 <= ny < grid.shape[1] and 
                    not grid[nx, ny]):
                    return True
        return False
    
    def map_pattern_to_params(self, pattern_points, param_bounds):
        """
        将Lichtenberg图案映射到参数空间
        
        Parameters:
        -----------
        pattern_points : array
            Lichtenberg图案的点
        param_bounds : list of tuples
            参数边界 [(min1, max1), (min2, max2), ...]
        
        Returns:
        --------
        params : array
            映射后的参数向量
        """
        if len(pattern_points) == 0:
            # 如果没有图案点，返回随机参数
            return np.random.uniform(
                [bounds[0] for bounds in param_bounds],
                [bounds[1] for bounds in param_bounds]
            )
        
        # 计算图案的统计特征
        center = np.mean(pattern_points, axis=0)
        spread = np.std(pattern_points, axis=0)
        density = len(pattern_points) / (self.Rc ** 2)
        
        # 将统计特征映射到参数空间
        params = []
        for i, (min_val, max_val) in enumerate(param_bounds):
            if i == 0:  # 第一个参数基于中心位置
                param = min_val + (center[0] / (2 * self.Rc)) * (max_val - min_val)
            elif i == 1:  # 第二个参数基于中心位置
                param = min_val + (center[1] / (2 * self.Rc)) * (max_val - min_val)
            else:  # 其他参数基于密度和分布
                param = min_val + density * (max_val - min_val)
            
            # 确保参数在边界内
            param = np.clip(param, min_val, max_val)
            params.append(param)
        
        return np.array(params)
    
    def is_dominated(self, obj1, obj2):
        """检查obj1是否被obj2支配"""
        return np.all(obj2 <= obj1) and np.any(obj2 < obj1)
    
    def update_pareto_front(self, solutions, objectives):
        """更新Pareto前沿"""
        non_dominated = []
        non_dominated_solutions = []
        
        for i, (solution, objective) in enumerate(zip(solutions, objectives)):
            dominated = False
            for other_objective in objectives:
                if self.is_dominated(objective, other_objective):
                    dominated = True
                    break
            
            if not dominated:
                non_dominated.append(objective)
                non_dominated_solutions.append(solution)
        
        # 更新全局Pareto前沿
        all_objectives = self.pareto_front + non_dominated
        all_solutions = self.pareto_solutions + non_dominated_solutions
        
        final_non_dominated = []
        final_solutions = []
        
        for i, (solution, objective) in enumerate(zip(all_solutions, all_objectives)):
            dominated = False
            for other_objective in all_objectives:
                if self.is_dominated(objective, other_objective):
                    dominated = True
                    break
            
            if not dominated:
                final_non_dominated.append(objective)
                final_solutions.append(solution)
        
        self.pareto_front = final_non_dominated
        self.pareto_solutions = final_solutions
    
    def optimize(self, param_bounds):
        """
        执行MOLA优化
        
        Parameters:
        -----------
        param_bounds : list of tuples
            参数边界 [(min1, max1), (min2, max2), ...]
        
        Returns:
        --------
        best_solution : array
            最优解
        best_objectives : array
            最优目标值
        """
        print("开始MOLA多目标优化...")
        
        for iteration in range(self.iterations):
            # 1. 创建Lichtenberg图案
            pattern = self.create_lichtenberg_pattern(self.Rc, self.Np, self.S)
            
            # 2. 生成候选解
            solutions = []
            objectives = []
            
            # 全局搜索（基于ref参数）
            global_count = int(self.population_size * self.ref)
            for _ in range(global_count):
                # 使用Lichtenberg图案生成参数
                params = self.map_pattern_to_params(pattern, param_bounds)
                solutions.append(params)
                
                # 评估目标函数
                try:
                    obj_values = self.objective_function(params)
                    objectives.append(obj_values)
                except Exception as e:
                    print(f"评估失败: {e}")
                    continue
            
            # 局部搜索（在Pareto前沿附近搜索）
            local_count = self.population_size - global_count
            if self.pareto_front and local_count > 0:
                for _ in range(local_count):
                    # 从Pareto前沿中选择一个解作为基础
                    base_solution = self.pareto_solutions[np.random.randint(len(self.pareto_solutions))]
                    
                    # 添加小的扰动
                    perturbation = np.random.normal(0, 0.1, len(base_solution))
                    params = base_solution + perturbation
                    
                    # 确保参数在边界内
                    for i, (min_val, max_val) in enumerate(param_bounds):
                        params[i] = np.clip(params[i], min_val, max_val)
                    
                    solutions.append(params)
                    
                    try:
                        obj_values = self.objective_function(params)
                        objectives.append(obj_values)
                    except Exception as e:
                        print(f"局部搜索评估失败: {e}")
                        continue
            
            # 3. 更新Pareto前沿
            if objectives:
                self.update_pareto_front(solutions, objectives)
                
                # 计算当前Pareto前沿的大小
                print(f"Iteration {iteration+1}/{self.iterations} - "
                      f"Pareto Front Size: {len(self.pareto_front)}")
                
                # 显示当前最优解（基于第一个目标）
                if self.pareto_front:
                    best_idx = np.argmin([obj[0] for obj in self.pareto_front])
                    best_obj = self.pareto_front[best_idx]
                    print(f"  Best Objective: {best_obj}")
        
        # 返回最优解（基于第一个目标）
        if self.pareto_front:
            best_idx = np.argmin([obj[0] for obj in self.pareto_front])
            return self.pareto_solutions[best_idx], self.pareto_front[best_idx]
        else:
            print("警告：没有找到可行解")
            return None, None
    
    def get_pareto_front(self):
        """获取完整的Pareto前沿"""
        return self.pareto_solutions, self.pareto_front
    
    def plot_pareto_front(self):
        """绘制Pareto前沿"""
        if len(self.pareto_front) < 2:
            print("Pareto前沿点数不足，无法绘图")
            return
        
        objectives = np.array(self.pareto_front)
        
        plt.figure(figsize=(10, 6))
        plt.scatter(objectives[:, 0], objectives[:, 1], c='red', s=50, alpha=0.7)
        plt.xlabel('目标1')
        plt.ylabel('目标2')
        plt.title('MOLA Pareto前沿')
        plt.grid(True, alpha=0.3)
        plt.show() 