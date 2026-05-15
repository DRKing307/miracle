import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# 禁用警告
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings("ignore")

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# 配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(BASE_DIR, "train.xlsx")
TEST_FILE = os.path.join(BASE_DIR, "test.xlsx")
VERIFY_FILE = os.path.join(BASE_DIR, "verify.xlsx")

# ============================================================
# 全局变量
# ============================================================
NUMERIC_COLS = [
    '酸碱度', '碳酸氢根离子浓度', '白细胞计数', '红细胞计数', '血红蛋白含量', 
    '中性细胞数', '血小板计数', '淋巴细胞数', '单核细胞', '尿素', '肌酐', '尿酸', 
    '总胆固醇', '甘油三酯', '高密度脂蛋白胆固醇', '低密度脂蛋白胆固醇', 
    '谷丙转氨酶', '谷草转氨酶', '碱性磷酸酶', '胱抑素C', '甲状腺素', '三碘甲状原氨酸', 
    '游离甲状腺素', '游离三碘甲状原氨酸', '促甲状腺刺激激素', '甲状腺微粒体抗体', 
    '甲状腺球蛋白抗体', '促甲状腺激素受体抗体', 'C反应蛋白', '铁蛋白', '转铁蛋白', 
    '羟基维生素D', '甲状旁腺素', '糖化血红蛋白', '葡萄糖', 'C肽', '胰岛素', '微量白蛋白', 
    '尿肌酐', '尿微量白蛋白尿肌酐', '促肾上腺皮质激素', '皮质醇', '黄体生成素', 
    '卵泡刺激素', '雌二醇', '睾酮', '孕酮', '泌乳素', '胰岛素样生长因子1', 
    '胰岛素样生长因子结合蛋白3', '骨钙素', '抗人胰岛素抗体', '谷氨酸脱羧酶抗体', 
    '铁', '钾', '钙', 'B淋巴细胞百分数', 
    'B淋巴细胞数', 'NK细胞百分数', 'NK细胞数', 'T4T8', 'T4淋巴细胞百分数', 'T4淋巴细胞数', 
    'T8淋巴细胞百分数', 'T8淋巴细胞数', '双阳性T淋巴细胞百分数', '双阳性T淋巴细胞数', 
    '总T淋巴细胞百分数', '总T淋巴细胞数', '白介素1', '白介素10', '白介素12', '白介素17', 
    '白介素2', '白介素4', '白介素5', '白介素6', '白介素8', '干扰素Α', '干扰素Γ', 
    '肿瘤坏死因子Α', '降钙素原', '凝血酶原时间', '活化部分凝血活酶时间', '凝血酶时间', 
    '国际标准化比值', '纤维蛋白原', 'D二聚体测定', '抗肺炎衣原体抗体IGG', 
    '抗肺炎衣原体抗体IGM', '抗合胞病毒抗体IGM', '抗嗜肺军团菌抗体IGM', '抗嗜肺军团菌抗体IGG', 
    '抗肺炎支原体抗体', '抗单纯疱疹病毒I型抗体IGG', '抗单纯疱疹病毒I型抗体IGM', 
    '抗单纯疱疹病毒II型抗体IGG', '抗单纯疱疹病毒II型抗体IGM', '抗风疹病毒抗体IGG', 
    '抗风疹病毒抗体IGM', '抗弓形虫抗体IGG', '抗弓形虫抗体IGM', '抗巨细胞病毒抗体IGG', 
    '抗巨细胞病毒抗体IGM', '抗柯萨奇病毒抗体IGM'
]

# 抗体指标列表（需要二值化处理）
ANTIBODY_COLS = [
    '抗肺炎衣原体抗体IGM', '抗肺炎衣原体抗体IGG', '抗合胞病毒抗体IGM', 
    '抗嗜肺军团菌抗体IGM', '抗嗜肺军团菌抗体IGG', '抗肺炎支原体抗体', 
    '抗单纯疱疹病毒I型抗体IGG', '抗单纯疱疹病毒I型抗体IGM', 
    '抗单纯疱疹病毒II型抗体IGG', '抗单纯疱疹病毒II型抗体IGM', 
    '抗风疹病毒抗体IGG', '抗风疹病毒抗体IGM', '抗弓形虫抗体IGG', 
    '抗弓形虫抗体IGM', '抗巨细胞病毒抗体IGG', '抗巨细胞病毒抗体IGM', 
    '抗柯萨奇病毒抗体IGM'
]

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

def load_data(path):
    """加载Excel文件，处理不等式符号"""
    df = pd.read_excel(path)
    
    # 处理数值列
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].apply(parse_inequality)
    
    return df

# ============================================================
# MIRACLE 模型
# ============================================================
class MIRACLE:
    """基于TensorFlow的MIRACLE模型"""
    
    def __init__(self, num_inputs, num_outputs, n_hidden=32, lr=0.0005, 
                 reg_lambda=0.01, reg_beta=0.01, reg_m=3.0, max_steps=300, window=3):
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.n_hidden = n_hidden
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.reg_beta = reg_beta
        self.reg_m = reg_m
        self.max_steps = max_steps
        self.window = window
        
        # 导入TensorFlow并启用v1兼容模式
        import tensorflow as tf
        import tensorflow.compat.v1 as tf1
        tf1.disable_eager_execution()  # 禁用Eager Execution，启用图模式
        self.tf = tf
        self.tf1 = tf1
        self.sess = None
    
    def build(self):
        """构建模型"""
        tf = self.tf
        tf1 = self.tf1
        
        self.X_input = tf1.placeholder(tf.float32, [None, self.num_inputs])
        self.X_mask = tf1.placeholder(tf.float32, [None, self.num_inputs])
        self.X_seed = tf1.placeholder(tf.float32, [None, self.num_inputs])
        
        # 隐藏层
        W1 = tf1.Variable(tf.random.normal([self.num_inputs, self.n_hidden], stddev=0.1))
        b1 = tf1.Variable(tf.zeros([self.n_hidden]))
        h1 = tf.nn.elu(tf.matmul(self.X_input, W1) + b1)
        
        # 输出层
        W2 = tf1.Variable(tf.random.normal([self.n_hidden, self.num_outputs], stddev=0.1))
        b2 = tf1.Variable(tf.zeros([self.num_outputs]))
        self.output = tf.matmul(h1, W2) + b2
        
        # 损失函数
        rec_loss = tf.reduce_mean((self.X_mask * (self.output - self.X_seed)) ** 2)
        
        # L1正则化
        l1_loss = self.reg_lambda * tf.reduce_sum(tf.abs(W2))
        
        # DAG约束
        dag_loss = self.reg_beta * tf.reduce_sum(tf.maximum(0.0, self.reg_m - tf.reduce_sum(W2, axis=1)))
        
        self.loss = rec_loss + l1_loss + dag_loss
        
        # 优化器
        self.optimizer = tf1.train.AdamOptimizer(self.lr).minimize(self.loss)
        
        # 初始化
        self.sess = tf1.Session()
        self.sess.run(tf1.global_variables_initializer())
    
    def fit(self, X_seed, X_mask):
        """训练模型"""
        if self.sess is None:
            self.build()
        
        tf = self.tf
        
        X_input = X_seed.copy()
        n = X_seed.shape[0]
        
        for step in range(self.max_steps):
            # 随机选择窗口内的样本
            idx = np.random.randint(0, n - self.window + 1)
            batch_mask = X_mask[idx:idx+self.window]
            batch_seed = X_seed[idx:idx+self.window]
            batch_input = X_input[idx:idx+self.window]
            
            _, loss_val, output_val = self.sess.run(
                [self.optimizer, self.loss, self.output],
                feed_dict={
                    self.X_input: batch_input,
                    self.X_mask: batch_mask,
                    self.X_seed: batch_seed
                }
            )
            
            # 更新输入
            X_input[idx:idx+self.window] = batch_mask * batch_seed + (1 - batch_mask) * output_val
        
        # 最终预测
        final_output = self.sess.run(self.output, feed_dict={self.X_input: X_input})
        return X_mask * X_seed + (1 - X_mask) * final_output
    
    def predict(self, X_seed, X_mask):
        """预测（使用训练好的模型）"""
        if self.sess is None:
            self.build()
        
        X_input = X_seed.copy()
        n = X_seed.shape[0]
        
        for step in range(self.max_steps):
            # 随机选择窗口内的样本
            idx = np.random.randint(0, n - self.window + 1)
            batch_mask = X_mask[idx:idx+self.window]
            batch_seed = X_seed[idx:idx+self.window]
            batch_input = X_input[idx:idx+self.window]
            
            _, loss_val, output_val = self.sess.run(
                [self.optimizer, self.loss, self.output],
                feed_dict={
                    self.X_input: batch_input,
                    self.X_mask: batch_mask,
                    self.X_seed: batch_seed
                }
            )
            
            # 更新输入
            X_input[idx:idx+self.window] = batch_mask * batch_seed + (1 - batch_mask) * output_val
        
        # 最终预测
        final_output = self.sess.run(self.output, feed_dict={self.X_input: X_input})
        return X_mask * X_seed + (1 - X_mask) * final_output
    
    def save_weights(self, path):
        """保存模型权重"""
        if self.sess is not None:
            tf1 = self.tf1
            all_vars = tf1.trainable_variables()
            weights = {}
            for var in all_vars:
                weights[var.name] = self.sess.run(var)
            np.savez(path, **weights)
    
    def close(self):
        """关闭会话"""
        if self.sess is not None:
            self.sess.close()
            self.sess = None

# ============================================================
# 训练与预测
# ============================================================
def train_model(train_df, use_existing_params=False, enable_grid_search=True):
    """训练MIRACLE模型
    
    参数:
        train_df: 训练数据
        use_existing_params: 是否使用已有训练参数（默认False）
        enable_grid_search: 是否进行参数搜索（默认True）
    """
    print("开始训练...")

    # 获取实际存在于训练集中的列（包含分类列）
    available_cols = [col for col in NUMERIC_COLS if col in train_df.columns]
    
    # 如果存在分类列，也加入到训练特征中
    if '分类' in train_df.columns:
        available_cols.append('分类')
        print("已将分类列加入训练特征")

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(train_df[available_cols].fillna(train_df[available_cols].mean()))

    # MIRACLE训练（使用均值填充作为初始seed）
    df_mask = train_df[available_cols].isnull().values
    X_mask = 1 - df_mask.astype(float)
    X_seed = scaled_data

    model = MIRACLE(num_inputs=len(available_cols), num_outputs=len(available_cols))
    model.fit(X_seed, X_mask)
    print("MIRACLE训练完成")

    # 保存模型权重
    model.save_weights(os.path.join(OUTPUT_DIR, "miracle_weights.npz"))

    # 保存scaler参数
    scaler_params = {
        "mean_": scaler.mean_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "n_features_in_": scaler.n_features_in_,
        "columns": available_cols
    }
    with open(os.path.join(OUTPUT_DIR, "scaler_params.json"), 'w') as f:
        json.dump(scaler_params, f, indent=2)

    # 用MIRACLE模型填充训练集的缺失值
    train_predicted_scaled = model.predict(scaled_data, X_mask)
    train_predicted = scaler.inverse_transform(train_predicted_scaled)

    # 创建填充后的训练数据
    train_filled = train_df.copy()
    for i, col in enumerate(available_cols):
        train_filled[col] = train_predicted[:, i]

    # 对抗体指标进行二值化处理
    for col in ANTIBODY_COLS:
        if col in available_cols:
            idx = available_cols.index(col)
            train_filled[col] = (train_predicted[:, idx] > 0.5).astype(int)

    # 训练分类器（不填充缺失值，直接使用原始数据）
    classifier = None
    final_features = None
    feature_info = None
    if '分类' in train_df.columns:
        # 使用原始训练数据（含缺失值）训练分类器
        classifier, final_features, feature_info = train_classifier(
            train_df, available_cols, train_df['分类'].values,
            use_existing_params=use_existing_params,
            enable_grid_search=enable_grid_search
        )

    # 只在预测阶段输出测试集准确率，不输出训练集准确率
    # evaluate_medical_classification(train_df, train_df, available_cols, classifier, final_features, feature_info)

    return model, scaler, available_cols, classifier, final_features, feature_info

def predict_and_fill(test_df, verify_df, model, scaler, available_cols, classifier=None, final_features=None, feature_info=None):
    """使用模型预测，并只填充verify中非空的数据"""
    print("开始预测...")

    # 预测时使用的列（排除测试集中不存在的列）
    predict_cols = [col for col in available_cols if col in test_df.columns]
    
    # 如果分类列在训练时存在但测试时不存在，需要用训练集均值填充
    train_means = pd.Series(scaler.mean_, index=available_cols)
    
    # 准备测试数据（确保维度与训练一致）
    test_data = test_df[predict_cols].copy()
    if '分类' in available_cols and '分类' not in test_df.columns:
        # 如果测试集没有分类列，用训练集的分类均值填充
        test_data['分类'] = train_means['分类']
        predict_cols.append('分类')
        print("测试集缺少分类列，已用训练集均值填充")

    scaled_test = scaler.transform(test_data.fillna(train_means))

    # 创建mask：只有verify中非空的位置才需要填充
    verify_mask = ~verify_df[predict_cols].isnull().values
    test_mask = ~test_df[predict_cols].isnull().values

    # 最终mask：test中为空但verify中非空的位置需要预测填充
    final_mask = ~test_mask & verify_mask
    X_mask = 1 - final_mask.astype(float)  # 1表示保留原值，0表示需要预测

    # 使用模型预测
    X_seed = scaled_test
    predicted_scaled = model.predict(X_seed, X_mask)
    predicted = scaler.inverse_transform(predicted_scaled)

    # 创建结果DataFrame
    result_df = test_df.copy()

    # 只填充verify中非空的位置（排除分类列）
    numeric_predict_cols = [col for col in predict_cols if col != '分类']
    
    for i, col in enumerate(numeric_predict_cols):
        if col in result_df.columns:
            # 只更新那些test中为空但verify中非空的位置
            mask_col = final_mask[:, predict_cols.index(col)]
            result_df.loc[mask_col, col] = predicted[mask_col, i]

    # 对抗体指标进行二值化处理
    for col in ANTIBODY_COLS:
        if col in result_df.columns and col in predict_cols:
            # 只对新填充的值进行二值化
            idx = predict_cols.index(col)
            mask_col = final_mask[:, idx]
            result_df.loc[mask_col, col] = (result_df.loc[mask_col, col] > 0.5).astype(int)

    # 计算预测准确率（与非抗体指标比较）
    print("\n" + "=" * 50)
    print("     挡位                 准确率  ")
    print("=" * 50)

    # 获取非抗体指标（连续型指标适合偏差评估）
    continuous_cols = [col for col in predict_cols if col not in ANTIBODY_COLS and col != '分类']

    # 获取verify_df中对应的数据
    verify_values = verify_df[predict_cols].values

    for threshold in [20, 50, 100]:
        total_count = 0
        accurate_count = 0

        for i, col in enumerate(continuous_cols):
            mask_col = final_mask[:, i]
            if mask_col.sum() == 0:
                continue

            pred_values = predicted[mask_col, i]
            true_values = verify_values[mask_col, i]

            # 计算偏差
            errors = np.abs(pred_values - true_values)
            accurate_count += np.sum(errors <= threshold)
            total_count += len(errors)

        if total_count > 0:
            accuracy = accurate_count / total_count * 100
            print(f"     ±{threshold:3d}                 {accuracy:.2f}%")

    # 医学分类评估
    evaluate_medical_classification(result_df, verify_df, predict_cols, classifier, final_features, feature_info)

    # 保存结果
    result_df.to_excel(os.path.join(OUTPUT_DIR, "predicted_result.xlsx"), index=False)
    print(f"\n预测完成！结果已保存到 {os.path.join(OUTPUT_DIR, 'predicted_result.xlsx')}")

    # 生成填充前后对比表格
    print("\n生成填充前后对比表...")
    
    # 找到被填充的位置（test为空但verify非空的位置）
    filled_mask = final_mask
    
    # 创建对比DataFrame
    comparison_data = []
    
    for row_idx in range(len(test_df)):
        # 找出这一行被填充的列
        row_filled_cols = []
        for col_idx, col in enumerate(predict_cols):
            if col in test_df.columns and col in verify_df.columns:
                if filled_mask[row_idx, col_idx]:
                    original_val = test_df.iloc[row_idx][col]
                    filled_val = result_df.iloc[row_idx][col]
                    row_filled_cols.append({
                        '行号': row_idx,
                        '列名': col,
                        '填充前': original_val if pd.notna(original_val) else '空值',
                        '填充后': filled_val,
                        '验证值': verify_df.iloc[row_idx][col] if col in verify_df.columns else 'N/A'
                    })
        
        # 只添加有填充的行
        if row_filled_cols:
            comparison_data.extend(row_filled_cols)
    
    # 保存对比表格
    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        comparison_path = os.path.join(OUTPUT_DIR, "fill_comparison.xlsx")
        comparison_df.to_excel(comparison_path, index=False)
        print(f"对比表已保存到 {comparison_path}")
        print(f"共填充了 {len(comparison_df)} 个单元格，涉及 {comparison_df['行号'].nunique()} 行数据")
    else:
        print("没有需要填充的数据，无需生成对比表")
    
    return result_df

def feature_engineering(df, feature_cols, feature_info=None):
    """特征工程：构建交互项、统计特征等（支持缺失值）"""
    df_eng = df.copy()
    
    # 使用feature_info中的特征列表（如果存在），确保训练/预测特征一致
    if feature_info is not None and 'numeric_features' in feature_info:
        numeric_features = feature_info['numeric_features']
    else:
        numeric_features = [col for col in feature_cols if col != '分类']

    # 如果是训练阶段，生成特征信息
    if feature_info is None:
        # 1. 构建特征交互项（选择重要的医学指标）
        interaction_pairs = []
        # 血糖相关交互
        if '葡萄糖' in numeric_features:
            if '糖化血红蛋白' in numeric_features:
                interaction_pairs.append(('葡萄糖', '糖化血红蛋白'))
            if 'C肽' in numeric_features:
                interaction_pairs.append(('葡萄糖', 'C肽'))
        # 酸碱平衡相关交互
        if '酸碱度' in numeric_features and '碳酸氢根离子浓度' in numeric_features:
            interaction_pairs.append(('酸碱度', '碳酸氢根离子浓度'))
        # 血脂相关交互
        if '总胆固醇' in numeric_features and '甘油三酯' in numeric_features:
            interaction_pairs.append(('总胆固醇', '甘油三酯'))

        # 添加交互项（保留缺失值）
        for col1, col2 in interaction_pairs:
            if col1 in df_eng.columns and col2 in df_eng.columns:
                # 只有当两个值都不为空时才计算交互项
                df_eng[f'{col1}×{col2}'] = df_eng[col1] * df_eng[col2]

        # 2. 添加统计特征
        if len(numeric_features) > 0:
            # 行统计（跳过NaN计算）
            df_eng['行均值'] = df_eng[numeric_features].mean(axis=1, skipna=True)
            df_eng['行标准差'] = df_eng[numeric_features].std(axis=1, skipna=True)
            df_eng['行最小值'] = df_eng[numeric_features].min(axis=1, skipna=True)
            df_eng['行最大值'] = df_eng[numeric_features].max(axis=1, skipna=True)

        # 3. 添加缺失值计数特征
        df_eng['缺失值数量'] = df_eng[numeric_features].isnull().sum(axis=1)
        df_eng['缺失值比例'] = df_eng[numeric_features].isnull().mean(axis=1)

        # 4. 对抗体列进行二值化特征（已经是0/1）
        antibody_features = [col for col in numeric_features if col in ANTIBODY_COLS]

        # 定义最终特征列表
        final_features = numeric_features.copy()
        for col1, col2 in interaction_pairs:
            final_features.append(f'{col1}×{col2}')
        final_features.extend(['行均值', '行标准差', '行最小值', '行最大值', '缺失值数量', '缺失值比例'])

        # 保存特征信息
        feature_info = {
            'numeric_features': numeric_features,
            'interaction_pairs': interaction_pairs,
            'antibody_features': antibody_features,
            'final_features': final_features
        }

    # 如果是预测阶段，使用已有的特征信息
    else:
        # 1. 添加交互项
        for col1, col2 in feature_info.get('interaction_pairs', []):
            col_name = f'{col1}×{col2}'
            if col1 in df_eng.columns and col2 in df_eng.columns:
                df_eng[col_name] = df_eng[col1] * df_eng[col2]
            else:
                # 如果缺少某个列，填充NaN
                df_eng[col_name] = np.nan

        # 2. 添加统计特征
        if len(numeric_features) > 0:
            df_eng['行均值'] = df_eng[numeric_features].mean(axis=1, skipna=True)
            df_eng['行标准差'] = df_eng[numeric_features].std(axis=1, skipna=True)
            df_eng['行最小值'] = df_eng[numeric_features].min(axis=1, skipna=True)
            df_eng['行最大值'] = df_eng[numeric_features].max(axis=1, skipna=True)

        # 3. 添加缺失值计数特征
        df_eng['缺失值数量'] = df_eng[numeric_features].isnull().sum(axis=1)
        df_eng['缺失值比例'] = df_eng[numeric_features].isnull().mean(axis=1)

        # 使用训练时定义的特征列表
        final_features = feature_info.get('final_features', [])

    # 确保所有特征都存在（缺失值用NaN填充）
    for feat in final_features:
        if feat not in df_eng.columns:
            df_eng[feat] = np.nan

    return df_eng, final_features, feature_info

def train_classifier(df, feature_cols, labels, use_existing_params=False, enable_grid_search=True):
    """训练XGBoost分类器
    
    参数:
        df: 数据DataFrame
        feature_cols: 特征列名列表
        labels: 标签数组
        use_existing_params: 是否使用已有训练参数（默认False）
            - True: 优先加载已保存模型参数，如果没有则使用默认参数
            - False: 进行参数搜索训练（enable_grid_search=True时）
    """
    # 导入必要的库
    import numpy as np
    
    # 确保安装了XGBoost
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("请先安装XGBoost：pip install xgboost")
    
    # 检查是否有已保存的模型
    model_path = os.path.join(OUTPUT_DIR, 'xgb_classifier.pkl')
    saved_model_info = None
    
    if use_existing_params and os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                saved_model_info = pickle.load(f)
            print(f"✅ 已加载已有模型: {model_path}")
            saved_model_info_best_params = saved_model_info.get('best_params', None)
            if saved_model_info_best_params:
                print(f"   保存的最佳参数: {saved_model_info_best_params}")
            else:
                print(f"   保存的最佳参数: 无")
        except ModuleNotFoundError as e:
            print(f"❌ 加载模型失败：当前环境缺少依赖模块")
            print(f"   错误信息: {e}")
            print(f"   可能是因为模型是用其他Python环境训练的")
            print(f"   建议：1. 切换到正确的环境运行 或 2. 删除旧模型重新训练")
            saved_model_info = None
        except Exception as e:
            print(f"❌ 加载已有模型失败: {e}")
            print(f"   模型文件可能损坏或格式不正确")
            saved_model_info = None

    # 特征工程（保留缺失值）
    df_eng, final_features, feature_info = feature_engineering(df, feature_cols)

    # 准备特征（保留缺失值）
    X = df_eng[final_features].values
    y = labels

    # 使用LabelEncoder处理类别标签（确保从0开始的连续整数）
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 保存标签编码器到feature_info
    feature_info['label_encoder'] = le
    print(f"类别标签编码: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # 获取类别数量
    num_classes = len(le.classes_)
    
    # 样本权重处理类别不平衡
    unique_classes, class_counts = np.unique(y_encoded, return_counts=True)
    class_weights = len(y_encoded) / (len(unique_classes) * class_counts)
    sample_weight = np.array([class_weights[cls] for cls in y_encoded])

    # 检查GPU可用性
    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except ImportError:
        try:
            test_model = xgb.XGBClassifier(n_estimators=10, tree_method='hist', device='cuda', random_state=42)
            test_model.fit(np.random.randn(10, 5), np.array([0, 1] * 5))
            gpu_available = True
        except:
            pass
    if gpu_available:
        print("使用GPU训练")
    else:
        print("使用CPU训练")
    
    # 设备配置（兼容XGBoost 2.0+版本）
    device_config = {
        'tree_method': 'hist',  # 使用直方图算法（GPU加速）
        'device': 'cuda' if gpu_available else 'cpu'
    }

    # 参数搜索或直接训练
    if saved_model_info is not None:
        # 使用已有模型的参数
        print("\n=== 使用已有训练参数 ===")
        best_params = saved_model_info.get('feature_info', {}).get('best_params', None)
        if best_params:
            print(f"✅ 已加载最佳参数: {best_params}")
            model = xgb.XGBClassifier(
                use_label_encoder=False,
                eval_metric='mlogloss',
                missing=np.nan,
                num_class=num_classes if num_classes > 2 else None,
                random_state=42,
                **best_params,
                **device_config
            )
            model.fit(X, y_encoded, sample_weight=sample_weight)
            feature_info['best_params'] = best_params
            feature_info['using_existing'] = True
        else:
            print("❌ 错误：已有模型没有保存的最佳参数")
            print("   请先使用选项2进行参数搜索训练，保存最佳参数后再使用模式1")
            print("   程序将终止...")
            raise SystemExit("没有可用的训练参数，请先进行参数搜索训练")
    elif enable_grid_search:
        print("\n=== 开始参数网格搜索 ===")
        param_grid = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.03, 0.05],
            'max_depth': [6, 8, 10],
            'gamma': [0, 0.1, 0.2],
            'reg_alpha': [0, 0.05, 0.1],
            'reg_lambda': [0.5, 1.0, 2.0]
        }

        base_model = xgb.XGBClassifier(
            use_label_encoder=False,
            eval_metric='mlogloss',
            missing=np.nan,
            num_class=num_classes if num_classes > 2 else None,
            random_state=42,
            **device_config
        )

        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X, y_encoded, sample_weight=sample_weight)
        
        print(f"\n最佳参数: {grid_search.best_params_}")
        print(f"交叉验证最佳得分: {grid_search.best_score_:.4f}")
        
        model = grid_search.best_estimator_
        feature_info['best_params'] = grid_search.best_params_
        feature_info['using_existing'] = False
    else:
        print("\n=== 使用默认参数训练 ===")
        model = xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=10,
            random_state=42,
            use_label_encoder=False,
            eval_metric='mlogloss',
            missing=np.nan,
            num_class=num_classes if num_classes > 2 else None,
            reg_alpha=0.05,
            reg_lambda=0.5,
            gamma=0.1,
            **device_config
        )
        model.fit(X, y_encoded, sample_weight=sample_weight)
        feature_info['best_params'] = None
        feature_info['using_existing'] = False

    print(f"\n分类器训练完成，使用了{len(final_features)}个特征（含特征工程，XGBoost直接处理缺失值）")

    # 保存模型到本地
    model_path = os.path.join(OUTPUT_DIR, 'xgb_classifier.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'feature_info': feature_info,
            'final_features': final_features
        }, f)
    print(f"模型已保存到: {model_path}")

    # 返回模型、最终特征列表和特征信息
    return model, final_features, feature_info

def evaluate_medical_classification(df, verify_df, available_cols, classifier=None, final_features=None, feature_info=None):
    """基于医学标准评估糖尿病和糖尿病酮酸中毒的分类正确率（支持缺失值）"""
    print("\n" + "=" * 50)
    print("   医学分类评估   ")
    print("=" * 50)

    # 检查分类标签列（1:糖尿病, 2:糖尿病酮酸中毒）
    if '分类' not in verify_df.columns:
        print("警告：验证数据中未找到分类标签列 '分类'")
        print("无法计算分类正确率")
        return

    # 如果有分类器，使用分类器预测
    if classifier is not None and final_features is not None and feature_info is not None:
        print("\n--- 使用训练好的分类器进行预测（含特征工程，直接处理缺失值）---")

        # 特征工程（保留缺失值，feature_engineering会确保特征一致性）
        df_eng, _, _ = feature_engineering(df, available_cols, feature_info)

        # 使用训练时定义的特征列表
        X = df_eng[final_features].values
        pred_encoded = classifier.predict(X)

        # 使用LabelEncoder解码预测结果
        le = feature_info.get('label_encoder')
        if le is not None:
            pred_labels = le.inverse_transform(pred_encoded)
        else:
            pred_labels = pred_encoded

        # 真实分类（1表示糖尿病，2表示糖尿病酮酸中毒）
        true_labels = verify_df['分类'].values
        true_diabetes = (true_labels == 1).astype(int)
        true_dka = (true_labels == 2).astype(int)
        pred_diabetes = (pred_labels == 1).astype(int)
        pred_dka = (pred_labels == 2).astype(int)

        # 计算准确率（正确的方式）
        # 糖尿病准确率 = 正确预测为糖尿病的数量 / 实际为糖尿病的总数
        diabetes_correct = np.sum((pred_labels == 1) & (true_labels == 1))
        diabetes_total = np.sum(true_labels == 1)
        diabetes_acc = diabetes_correct / diabetes_total * 100 if diabetes_total > 0 else 0
        
        # 酮酸中毒准确率 = 正确预测为酮酸中毒的数量 / 实际为酮酸中毒的总数
        dka_correct = np.sum((pred_labels == 2) & (true_labels == 2))
        dka_total = np.sum(true_labels == 2)
        dka_acc = dka_correct / dka_total * 100 if dka_total > 0 else 0
        
        # 整体准确率
        overall_acc = np.mean(pred_labels == true_labels) * 100

        # 打印诊断信息
        print(f"样本数: {len(true_labels)}")
        print(f"正确率：")
        print(f"  整体: {overall_acc:.2f}%")
        print(f"  糖尿病: {diabetes_acc:.2f}%")
        print(f"  酮酸中毒: {dka_acc:.2f}%")
    else:
        print("\n--- 使用医学标准规则进行判断 ---")
        # 预测分类
        pred_diabetes = classify_diabetes(df, available_cols)
        pred_dka = classify_diabetic_ketoacidosis(df, available_cols)

        # 真实分类（1表示糖尿病，2表示糖尿病酮酸中毒）
        true_labels = verify_df['分类'].values
        true_diabetes = (true_labels == 1).astype(int)
        true_dka = (true_labels == 2).astype(int)

        # 计算准确率
        diabetes_acc = np.mean(pred_diabetes == true_diabetes) * 100
        dka_acc = np.mean(pred_dka == true_dka) * 100

        print(f"糖尿病（标签=1）分类正确率: {diabetes_acc:.2f}%")
        print(f"糖尿病酮酸中毒（标签=2）分类正确率: {dka_acc:.2f}%")

def classify_diabetes(df, available_cols):
    """根据医学标准判断是否患有糖尿病"""
    # 糖尿病诊断标准（满足任一即可）
    # 1. 糖化血红蛋白 ≥ 6.5%
    # 2. 空腹血糖 ≥ 7.0 mmol/L
    # 3. 随机血糖 ≥ 11.1 mmol/L
    # 4. C肽水平降低（< 0.3 nmol/L 提示胰岛功能衰竭）

    result = np.zeros(len(df), dtype=int)

    if '糖化血红蛋白' in available_cols:
        result[df['糖化血红蛋白'] >= 6.5] = 1
    
    if '葡萄糖' in available_cols:
        result[df['葡萄糖'] >= 11.1] = 1
    
    if 'C肽' in available_cols:
        result[df['C肽'] < 0.3] = 1

    return result

def classify_diabetic_ketoacidosis(df, available_cols):
    """根据医学标准判断是否患有糖尿病酮酸中毒"""
    # 糖尿病酮酸中毒诊断标准：
    # 1. 血糖 > 13.9 mmol/L
    # 2. 酸中毒：pH < 7.3 或 碳酸氢根 < 15 mmol/L
    # 3. 酮体阳性（尿酮或血酮）

    result = np.zeros(len(df), dtype=int)

    has_high_glucose = False
    has_acidosis = False

    if '葡萄糖' in available_cols:
        has_high_glucose = df['葡萄糖'] > 13.9

    if '酸碱度' in available_cols:
        has_acidosis = df['酸碱度'] < 7.3
    
    if '碳酸氢根离子浓度' in available_cols:
        has_acidosis = has_acidosis | (df['碳酸氢根离子浓度'] < 15)

    result[has_high_glucose & has_acidosis] = 1

    return result

# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("   MIRACLE 训练与预测程序   ")
    print("=" * 50)
    
    # 检查文件是否存在
    if not os.path.exists(TRAIN_FILE):
        print(f"错误：未找到训练文件 {TRAIN_FILE}")
        exit(1)
    if not os.path.exists(TEST_FILE):
        print(f"错误：未找到测试文件 {TEST_FILE}")
        exit(1)
    if not os.path.exists(VERIFY_FILE):
        print(f"错误：未找到验证文件 {VERIFY_FILE}")
        exit(1)
    
    # 加载数据
    print("\n加载训练数据...")
    train_df = load_data(TRAIN_FILE)
    print(f"训练样本数量: {len(train_df)}")
    
    print("加载测试数据...")
    test_df = load_data(TEST_FILE)
    print(f"测试样本数量: {len(test_df)}")
    
    print("加载验证数据...")
    verify_df = load_data(VERIFY_FILE)
    print(f"验证样本数量: {len(verify_df)}")
    
    # 确保数据行数一致
    if len(test_df) != len(verify_df):
        print("警告：test和verify数据行数不一致！")
    
    # 训练选项说明
    print("\n" + "=" * 50)
    print("   训练选项   ")
    print("=" * 50)
    print("1: 使用已有训练参数（快速，如果已有保存的模型）")
    print("2: 进行参数搜索训练（耗时，获取最佳参数）")
    print("3: 使用默认参数快速训练（不进行参数搜索）")
    print("=" * 50)
    
    choice = input("请选择训练方式 (1/2/3，默认2): ").strip()
    
    if choice == '1':
        use_existing_params = True
        enable_grid_search = False
        print("选择: 使用已有训练参数")
    elif choice == '3':
        use_existing_params = False
        enable_grid_search = False
        print("选择: 使用默认参数快速训练")
    else:
        use_existing_params = False
        enable_grid_search = True
        print("选择: 进行参数搜索训练")
    
    # 训练模型
    model, scaler, available_cols, classifier, final_features, feature_info = train_model(
        train_df,
        use_existing_params=use_existing_params,
        enable_grid_search=enable_grid_search
    )

    # 预测并填充
    predict_and_fill(test_df, verify_df, model, scaler, available_cols, classifier, final_features, feature_info)
    
    # 关闭模型
    model.close()
    
    print("\n任务完成！")
