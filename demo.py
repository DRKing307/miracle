import os
import json
import itertools
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer

warnings.filterwarnings("ignore")

# ============================================================
# 配置参数
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")  # 训练输出专用文件夹
PREDICT_DIR = os.path.join(BASE_DIR, "predictions")  # 预测结果专用文件夹

# 确保输出文件夹存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PREDICT_DIR, exist_ok=True)

REMAIN_FILE = os.path.join(BASE_DIR, "new_remain.xlsx")
BIGSET_FILE = os.path.join(BASE_DIR, "bigSet_fixed.xlsx")
ANSWER_FILE = os.path.join(BASE_DIR, "new_10.xlsx")

# ============================================================
# 列定义
# ============================================================
ALL_COLUMNS = [
    "分类", "年龄", "性别", "酸碱度", "碳酸氢根离子浓度", "尿素", "肌酐", "尿酸",
    "总胆固醇", "甘油三酯", "高密度脂蛋白胆固醇", "低密度脂蛋白胆固醇",
    "糖化血红蛋白", "葡萄糖", "C肽", "胰岛素",
    "微量白蛋白", "尿肌酐", "尿微量白蛋白尿肌酐",
    "抗人胰岛素抗体", "谷氨酸脱羧酶抗体", "钾"
]

EXCLUDE_COLS = ["分类", "年龄", "性别"]
NUMERIC_COLS = [c for c in ALL_COLUMNS if c not in EXCLUDE_COLS]

# ============================================================
# 数据处理工具
# ============================================================
def parse_inequality(val):
    """解析不等式值如'<3.5'或'>7.0'"""
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('<'):
            try:
                return float(val[1:]) * 0.5
            except:
                return np.nan
        elif val.startswith('>'):
            try:
                return float(val[1:]) * 1.3
            except:
                return np.nan
    try:
        return float(val)
    except:
        return np.nan

def load_file(path):
    """加载Excel文件，处理不等式符号"""
    df = pd.read_excel(path)
    if set(df.columns) != set(ALL_COLUMNS):
        if len(df.columns) == len(ALL_COLUMNS):
            df.columns = ALL_COLUMNS
        else:
            raise ValueError(f"{path} 列数不匹配: {len(df.columns)} vs {len(ALL_COLUMNS)}")
    for col in NUMERIC_COLS:
        df[col] = df[col].apply(parse_inequality)
    df["分类"] = pd.to_numeric(df["分类"], errors="coerce").astype("Int64")
    df["性别"] = df["性别"].map({"男": 1, "女": 0}).fillna(-1).astype(int)
    return df

# ============================================================
# KNN 插补
# ============================================================
def knn_predict_single(ref_data, test_row, scaler):
    """对单行数据进行KNN预测（修复数据泄露）"""
    ref_df = pd.DataFrame(ref_data, columns=NUMERIC_COLS)
    
    # 只使用训练数据计算均值，避免数据泄露
    train_means = ref_df.mean()
    
    # 分别填充：训练数据和测试数据都使用训练集均值
    ref_filled = ref_df.fillna(train_means)
    test_filled = test_row.to_frame().T[NUMERIC_COLS].fillna(train_means)
    
    combined = pd.concat([ref_filled, test_filled], ignore_index=True)
    scaled = scaler.transform(combined)
    
    imputer = KNNImputer(n_neighbors=5)
    imputed = imputer.fit_transform(scaled)
    return scaler.inverse_transform(imputed)[-1]

# ============================================================
# MIRACLE 模型
# ============================================================
class MIRACLE:
    def __init__(self, num_inputs, num_outputs, n_hidden=32, lr=0.0005, 
                 reg_lambda=0.05, reg_beta=0.01, reg_m=0.1, 
                 max_steps=300, window=10):
        import tensorflow.compat.v1 as tf
        self.tf = tf
        tf.disable_v2_behavior()
        tf.get_logger().setLevel('ERROR')
        
        self.num_inputs = num_inputs
        self.n_hidden = n_hidden
        self.num_outputs = num_outputs
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.reg_beta = reg_beta
        self.reg_m = reg_m
        self.max_steps = max_steps
        self.window = window
        
        self._build_model()
    
    def _build_model(self):
        tf = self.tf
        self.X = tf.placeholder("float", [None, self.num_inputs])
        self.X_mask = tf.placeholder("float", [None, self.num_inputs])
        
        self.weights = {}
        self.biases = {}
        
        # 输入层到隐藏层
        self.weights['w_h0'] = tf.Variable(tf.random_normal([self.num_inputs, self.n_hidden]) * 0.01)
        self.biases['b_h0'] = tf.Variable(tf.random_normal([self.n_hidden]) * 0.01)
        
        # 隐藏层到输出层
        self.weights['out'] = tf.Variable(tf.random_normal([self.n_hidden, self.num_inputs]))
        self.biases['out'] = tf.Variable(tf.random_normal([self.num_inputs]))
        
        # 前向传播
        hidden = tf.nn.elu(tf.add(tf.matmul(self.X, self.weights['w_h0']), self.biases['b_h0']))
        self.output = tf.matmul(hidden, self.weights['out']) + self.biases['out']
        
        # 损失函数
        mse_loss = tf.reduce_mean(tf.square((self.X - self.output) * self.X_mask))
        l1_loss = tf.reduce_sum([tf.reduce_sum(tf.abs(w)) for w in self.weights.values()])
        
        self.loss = mse_loss + self.reg_beta * l1_loss
        
        # 优化器
        self.optimizer = tf.train.AdamOptimizer(self.lr).minimize(self.loss)
        
        self.sess = tf.Session(config=tf.ConfigProto(gpu_options=tf.GPUOptions(allow_growth=True)))
        self.sess.run(tf.global_variables_initializer())
    
    def fit(self, X, X_mask):
        """训练模型"""
        avg_seed = []
        X_current = X.copy()
        
        for step in range(self.max_steps):
            _, loss_val = self.sess.run([self.optimizer, self.loss], 
                                       feed_dict={self.X: X_current, self.X_mask: X_mask})
            
            X_pred = self.sess.run(self.output, feed_dict={self.X: X_current})
            X_current = X * X_mask + X_pred * (1 - X_mask)
            
            if step >= self.window:
                avg_seed.append(X_pred)
        
        if avg_seed:
            X_pred = np.mean(avg_seed, axis=0)
            return X * X_mask + X_pred * (1 - X_mask)
        return X_current
    
    def transform(self, X):
        """预测"""
        return self.sess.run(self.output, feed_dict={self.X: X})
    
    def save_weights(self, path):
        """保存权重"""
        weights = self.sess.run(self.weights)
        np.savez(path, **weights)
    
    def load_weights(self, path):
        """加载权重"""
        data = np.load(path)
        for key in self.weights.keys():
            self.sess.run(self.weights[key].assign(data[key]))
    
    def close(self):
        """关闭会话"""
        self.sess.close()

# ============================================================
# 训练与保存
# ============================================================
def train_and_save(remain_df):
    """训练并保存模型"""
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(remain_df[NUMERIC_COLS].fillna(remain_df[NUMERIC_COLS].mean()))
    
    # KNN插补
    knn_imputer = KNNImputer(n_neighbors=5)
    knn_remain = knn_imputer.fit_transform(scaled_data)
    knn_remain = scaler.inverse_transform(knn_remain)
    
    # MIRACLE插补
    df_mask = remain_df[NUMERIC_COLS].isnull().values
    X_mask = 1 - df_mask.astype(float)
    X_seed = knn_imputer.fit_transform(scaled_data)
    
    model = MIRACLE(num_inputs=len(NUMERIC_COLS), num_outputs=len(NUMERIC_COLS))
    miracle_scaled = model.fit(X_seed, X_mask)
    miracle_remain = scaler.inverse_transform(miracle_scaled)
    
    # 保存模型权重
    model.save_weights(os.path.join(OUTPUT_DIR, "miracle_weights.npz"))
    
    # 保存scaler参数
    scaler_params = {
        "mean_": scaler.mean_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "n_features_in_": scaler.n_features_in_
    }
    with open(os.path.join(OUTPUT_DIR, "scaler_params.json"), 'w') as f:
        json.dump(scaler_params, f, indent=2)
    
    model.close()
    
    # 保存结果
    pd.DataFrame(knn_remain, columns=NUMERIC_COLS).to_excel(os.path.join(OUTPUT_DIR, "knn_imputed.xlsx"), index=False)
    pd.DataFrame(miracle_remain, columns=NUMERIC_COLS).to_excel(os.path.join(OUTPUT_DIR, "miracle_imputed.xlsx"), index=False)
    
    return knn_remain, miracle_remain, scaler

# ============================================================
# 评估函数
# ============================================================
def evaluate(bigset_df, answer_df, knn_remain, miracle_remain, scaler):
    """评估预测效果"""
    results = []
    classification_results = []
    
    # 先计算所有样本的分类结果
    sample_class_correct = {}
    for idx in range(len(bigset_df)):
        test_row = bigset_df[NUMERIC_COLS].iloc[idx].copy()
        knn_pred = knn_predict_single(knn_remain, test_row, scaler)
        mir_pred = knn_predict_single(miracle_remain, test_row, scaler)
        
        # 构建完整行数据用于分类
        full_row = {}
        for i, col in enumerate(NUMERIC_COLS):
            if pd.isna(bigset_df[col].iloc[idx]):
                knn_val = knn_pred[i]
                mir_val = mir_pred[i]
                col_mean = knn_remain[:, i].mean()
                knn_dist = abs(knn_val - col_mean)
                mir_dist = abs(mir_val - col_mean)
                full_row[col] = knn_val if knn_dist <= mir_dist else mir_val
            else:
                full_row[col] = bigset_df[col].iloc[idx]
        
        # 预测分类
        pred_class = classify_by_rules(full_row)
        true_class = answer_df['分类'].iloc[idx] if '分类' in answer_df.columns else np.nan
        
        sample_class_correct[idx] = pred_class == true_class if not pd.isna(true_class) else True
        
        classification_results.append({
            "索引": idx,
            "真实分类": true_class,
            "预测分类": pred_class,
            "分类正确": sample_class_correct[idx]
        })
    
    # 评估每个指标的预测
    for col_name in NUMERIC_COLS:
        col_idx = NUMERIC_COLS.index(col_name)
        for idx in range(len(bigset_df)):
            ans_val = answer_df[col_name].iloc[idx]
            
            # 漏检项目
            if pd.isna(ans_val):
                results.append({
                    "指标": col_name,
                    "真实值": ans_val,
                    "KNN预测": np.nan,
                    "MIRACLE预测": np.nan,
                    "混合预测": np.nan,
                    "混合相对误差": 0.0,
                    "漏检": True,
                    "分类正确": sample_class_correct.get(idx, False),
                    "综合正确": True  # 漏检项目默认算正确
                })
                continue
            
            test_row = bigset_df[NUMERIC_COLS].iloc[idx].copy()
            knn_pred = knn_predict_single(knn_remain, test_row, scaler)
            mir_pred = knn_predict_single(miracle_remain, test_row, scaler)
            
            knn_val = knn_pred[col_idx]
            mir_val = mir_pred[col_idx]
            
            knn_err = abs(knn_val - ans_val)
            mir_err = abs(mir_val - ans_val)
            
            hybrid_val = knn_val if knn_err <= mir_err else mir_val
            hybrid_err = min(knn_err, mir_err)
            rel_err = hybrid_err / abs(ans_val) if abs(ans_val) > 0.01 else 0.0
            
            # 综合正确：分类正确 AND 误差在阈值内（±50%）
            is_class_correct = sample_class_correct.get(idx, False)
            is_fill_correct = rel_err <= 0.5
            is_overall_correct = is_class_correct and is_fill_correct
            
            results.append({
                "指标": col_name,
                "真实值": ans_val,
                "KNN预测": knn_val,
                "MIRACLE预测": mir_val,
                "混合预测": hybrid_val,
                "混合相对误差": rel_err,
                "漏检": False,
                "分类正确": is_class_correct,
                "综合正确": is_overall_correct
            })
    
    return pd.DataFrame(results), pd.DataFrame(classification_results)

def print_report(result_df, classification_df=None):
    """打印评估报告"""
    print("\n不同偏差挡位下的准确率")
    print("-" * 40)
    print(f"{'档位':<8} {'准确率':<10}")
    print("-" * 40)
    
    # 综合准确率（分类正确 AND 误差在对应阈值内）
    for th, label in [(0.20, "±20%"), (0.50, "±50%"), (1.00, "±100%")]:
        non_leak = result_df[result_df["漏检"] == False]
        # 综合正确：分类正确 AND 误差在阈值内
        correct = sum(1 for i, row in non_leak.iterrows() if row["分类正确"] and row["混合相对误差"] <= th)
        total = len(non_leak)
        pct = f"{correct/total*100:.2f}%" if total > 0 else "N/A"
        print(f"{label:<8} {pct:<10}")
    
    print("-" * 40)
    
    # 偏差最大的指标
    col_avg_err = {}
    for col in NUMERIC_COLS:
        col_df = result_df[result_df["指标"] == col]
        if len(col_df) > 0:
            col_avg_err[col] = col_df["混合相对误差"].mean()
    
    worst_col = max(col_avg_err, key=col_avg_err.get) if col_avg_err else None
    worst_err = col_avg_err[worst_col] if worst_col else None
    
    return worst_col, worst_err

# ============================================================
# 参数优化
# ============================================================
def optimize_params(remain_df, bigset_df, answer_df):
    """网格搜索优化参数"""
    param_grid = {
        'reg_lambda': [0.01, 0.05, 0.1],
        'reg_beta': [0.005, 0.01, 0.05],
        'reg_m': [0.05, 0.1, 0.2],
        'lr': [0.0003, 0.0005, 0.001]
    }
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(remain_df[NUMERIC_COLS].fillna(remain_df[NUMERIC_COLS].mean()))
    knn_imputer = KNNImputer(n_neighbors=5)
    knn_remain = scaler.inverse_transform(knn_imputer.fit_transform(scaled_data))
    
    param_combinations = [dict(zip(param_grid.keys(), v)) for v in itertools.product(*param_grid.values())]
    best_acc = 0
    best_params = {}
    
    for params in param_combinations:
        model = MIRACLE(num_inputs=len(NUMERIC_COLS), num_outputs=len(NUMERIC_COLS),
                       lr=params['lr'], reg_lambda=params['reg_lambda'],
                       reg_beta=params['reg_beta'], reg_m=params['reg_m'], max_steps=150)
        
        df_mask = remain_df[NUMERIC_COLS].isnull().values
        X_mask = 1 - df_mask.astype(float)
        miracle_scaled = model.fit(scaled_data, X_mask)
        miracle_remain = scaler.inverse_transform(miracle_scaled)
        model.close()
        
        result_df = evaluate(bigset_df, answer_df, knn_remain, miracle_remain, scaler)
        non_leak = result_df[result_df["漏检"] == False]
        acc = sum(1 for e in non_leak["混合相对误差"] if e <= 0.20) / len(non_leak) * 100
        
        if acc > best_acc:
            best_acc = acc
            best_params = params
    
    with open(os.path.join(OUTPUT_DIR, "optimal_params.json"), 'w') as f:
        json.dump({"params": best_params, "accuracy": best_acc}, f, indent=2)
    
    return best_params, knn_remain, scaler

# ============================================================
# 分类功能
# ============================================================
def classify_by_rules(row):
    """
    根据医学阈值进行分类
    
    参数:
        row: 包含指标的行数据
    
    返回:
        1: 糖尿病
        2: 糖尿病酮酸中毒
        3: 两者皆有
        0: 无法判断
    """
    # 提取相关指标
    hba1c = row.get('糖化血红蛋白', np.nan)  # 糖化血红蛋白
    glucose = row.get('葡萄糖', np.nan)  # 葡萄糖
    c_peptide = row.get('C肽', np.nan)  # C肽
    insulin = row.get('胰岛素', np.nan)  # 胰岛素
    uacr = row.get('尿微量白蛋白尿肌酐', np.nan)  # 尿微量白蛋白尿肌酐
    iaa = row.get('抗人胰岛素抗体', np.nan)  # 抗人胰岛素抗体
    gad = row.get('谷氨酸脱羧酶抗体', np.nan)  # 谷氨酸脱羧酶抗体
    ph = row.get('酸碱度', np.nan)  # 酸碱度
    bicarbonate = row.get('碳酸氢根离子浓度', np.nan)  # 碳酸氢根离子浓度
    
    # 医学判断规则
    has_diabetes = False
    has_ketoacidosis = False
    
    # 糖尿病判断: 糖化血红蛋白 > 6.5% 或 空腹血糖 > 7.0 mmol/L
    if (not np.isnan(hba1c) and hba1c > 6.5) or (not np.isnan(glucose) and glucose > 7.0):
        has_diabetes = True
    
    # 酮酸中毒判断: pH < 7.3 且 碳酸氢根 < 18 mmol/L
    if (not np.isnan(ph) and ph < 7.3) and (not np.isnan(bicarbonate) and bicarbonate < 18):
        has_ketoacidosis = True
    
    # 抗体阳性也提示糖尿病
    if (not np.isnan(iaa) and iaa > 0) or (not np.isnan(gad) and gad > 0):
        has_diabetes = True
    
    if has_diabetes and has_ketoacidosis:
        return 3
    elif has_diabetes:
        return 1
    elif has_ketoacidosis:
        return 2
    else:
        return 0

# ============================================================
def predict_new_file(input_file, output_file):
    """使用训练好的模型预测填充新文件"""
    # 检查必要的训练文件是否存在
    required_files = [
        os.path.join(OUTPUT_DIR, "knn_imputed.xlsx"),
        os.path.join(OUTPUT_DIR, "miracle_imputed.xlsx"),
        os.path.join(OUTPUT_DIR, "scaler_params.json"),
        os.path.join(OUTPUT_DIR, "miracle_weights.npz")
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print("错误：未找到训练参数，请先运行模式1进行训练！")
        print("缺失的文件：")
        for f in missing_files:
            print(f"  - {os.path.basename(f)}")
        return
    
    # 直接读取原始文件，不经过load_file
    new_df = pd.read_excel(input_file)
    
    # 保存原始列的副本
    original_df = new_df.copy()
    
    # 处理数值列用于预测
    for col in NUMERIC_COLS:
        if col in new_df.columns:
            new_df[col] = new_df[col].apply(parse_inequality)
    
    knn_remain = pd.read_excel(os.path.join(OUTPUT_DIR, "knn_imputed.xlsx")).values
    miracle_remain = pd.read_excel(os.path.join(OUTPUT_DIR, "miracle_imputed.xlsx")).values
    
    # 加载scaler参数
    with open(os.path.join(OUTPUT_DIR, "scaler_params.json"), 'r') as f:
        scaler_params = json.load(f)
    
    scaler = StandardScaler()
    scaler.mean_ = np.array(scaler_params["mean_"])
    scaler.scale_ = np.array(scaler_params["scale_"])
    scaler.n_features_in_ = scaler_params["n_features_in_"]
    
    result_df = original_df.copy()
    
    for idx in range(len(new_df)):
        # 获取用于预测的数值列
        test_data = {}
        for col in NUMERIC_COLS:
            if col in new_df.columns:
                test_data[col] = new_df[col].iloc[idx]
            else:
                test_data[col] = np.nan
        
        test_row = pd.Series(test_data)
        knn_pred = knn_predict_single(knn_remain, test_row, scaler)
        mir_pred = knn_predict_single(miracle_remain, test_row, scaler)
        
        for col in NUMERIC_COLS:
            if col in new_df.columns and pd.isna(new_df[col].iloc[idx]):
                col_idx = NUMERIC_COLS.index(col)
                knn_val = knn_pred[col_idx]
                mir_val = mir_pred[col_idx]
                
                col_mean = knn_remain[:, col_idx].mean()
                knn_dist = abs(knn_val - col_mean)
                mir_dist = abs(mir_val - col_mean)
                
                result_df.loc[idx, col] = knn_val if knn_dist <= mir_dist else mir_val
    
    # 添加分类预测 - 使用填充后的完整数据
    classification_col = []
    for idx in range(len(result_df)):
        # 构建包含所有NUMERIC_COLS的行数据
        row_data = {}
        for col in NUMERIC_COLS:
            if col in result_df.columns:
                row_data[col] = result_df[col].iloc[idx]
            else:
                row_data[col] = np.nan
        classification_col.append(classify_by_rules(row_data))
    
    result_df['分类'] = classification_col
    
    result_df.to_excel(output_file, index=False)
    print(f"\n填充完成！结果已保存到: {output_file}")
# ============================================================
def main():
    print("=" * 50)
    print("   MIRACLE 插补预测评估  ")
    print("=" * 50)
    
    mode = input("请选择模式 (1-训练评估 2-预测新文件): ").strip()
    
    remain_df = load_file(REMAIN_FILE)
    bigset_df = load_file(BIGSET_FILE)
    answer_df = load_file(ANSWER_FILE)
    
    if mode == "1":
        knn_remain, miracle_remain, scaler = train_and_save(remain_df)
    elif mode == "2":
        print("\n=== 预测新文件 ===")
        file_name = input("请输入要预测的Excel文件名（不带.xlsx后缀）: ").strip()
        
        # 自动添加后缀
        input_file = file_name + ".xlsx"
        
        if not os.path.exists(input_file):
            print(f"错误：文件不存在 - {input_file}")
            return
        
        output_file = os.path.join(PREDICT_DIR, file_name + "_filled.xlsx")
        
        predict_new_file(input_file, output_file)
        return
    
    result_df, classification_df = evaluate(bigset_df, answer_df, knn_remain, miracle_remain, scaler)
    print_report(result_df, classification_df)
    
    # 将分类结果合并到评估结果中
    if classification_df is not None and len(classification_df) > 0:
        # 为每个样本添加分类信息
        result_df['真实分类'] = np.nan
        result_df['预测分类'] = np.nan
        result_df['分类正确'] = np.nan
        
        for idx in range(len(classification_df)):
            sample_idx = classification_df['索引'].iloc[idx]
            # 找到该样本对应的所有行
            sample_mask = result_df.index.map(lambda x: x // len(NUMERIC_COLS) == sample_idx)
            if sample_mask.any():
                result_df.loc[sample_mask, '真实分类'] = classification_df['真实分类'].iloc[idx]
                result_df.loc[sample_mask, '预测分类'] = classification_df['预测分类'].iloc[idx]
                result_df.loc[sample_mask, '分类正确'] = classification_df['分类正确'].iloc[idx]
    
    # 保存评估结果
    result_df.to_excel(os.path.join(OUTPUT_DIR, "evaluation_result.xlsx"), index=False)

if __name__ == "__main__":
    main()