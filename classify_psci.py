import pandas as pd
import numpy as np
from xlsxReader import read_xlsx
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def extract_labels(df):
    """从ID中提取标签"""
    df['label'] = df['id'].apply(lambda x: x[:4] if len(x) >= 4 else x)
    return df

def prepare_features(df):
    """准备特征数据"""
    # 移除非特征列
    feature_cols = [col for col in df.columns if col not in ['id', 'label']]
    X = df[feature_cols].values
    y = df['label'].values
    
    # 处理缺失值
    X = np.nan_to_num(X, nan=0)
    
    # 标签编码
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    return X, y_encoded, feature_cols, le

def evaluate_classifiers(X, y, label_encoder):
    """评估多个分类器"""
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 定义分类器
    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42),
        'Naive Bayes': GaussianNB(),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
    }
    
    results = {}
    
    print("\n" + "="*60)
    print("分类器性能评估")
    print("="*60)
    
    for name, clf in classifiers.items():
        # 训练
        clf.fit(X_train_scaled, y_train)
        
        # 预测
        y_pred = clf.predict(X_test_scaled)
        
        # 计算准确率
        accuracy = accuracy_score(y_test, y_pred)
        
        # 交叉验证
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=cv, scoring='accuracy')
        
        results[name] = {
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        print(f"\n{name}:")
        print(f"  测试集准确率: {accuracy:.4f}")
        print(f"  交叉验证准确率: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  分类报告:")
        # 将编码的标签转换回原始标签用于报告
        y_test_original = label_encoder.inverse_transform(y_test)
        y_pred_original = label_encoder.inverse_transform(y_pred)
        print(classification_report(y_test_original, y_pred_original))
    
    return results, X_train_scaled, X_test_scaled, y_train, y_test

def feature_importance_analysis(X_train, y_train, feature_names):
    """分析特征重要性"""
    print("\n" + "="*60)
    print("特征重要性分析 (Random Forest)")
    print("="*60)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n前20个最重要特征:")
    for i in range(min(20, len(feature_names))):
        print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
    
    return importances, indices

def main():
    file_path = r'前期文件\331.xlsx'
    
    # 读取数据
    df = read_xlsx(file_path)
    
    if df is None:
        print("读取数据失败")
        return
    
    # 提取标签
    df = extract_labels(df)
    
    print("\n" + "="*60)
    print("数据集信息")
    print("="*60)
    print(f"\n样本总数: {len(df)}")
    print(f"标签分布:")
    print(df['label'].value_counts())
    
    # 检查是否有nci标签
    unique_labels = df['label'].unique()
    print(f"\n唯一标签: {unique_labels}")
    
    if 'nci' not in unique_labels:
        print("\n注意: 数据中只有psci和pscn两类，没有nci标签")
        print("将进行二分类任务: psci vs pscn")
    
    # 准备特征
    X, y, feature_names, label_encoder = prepare_features(df)
    
    print(f"\n特征数量: {X.shape[1]}")
    
    # 评估分类器
    results, X_train, X_test, y_train, y_test = evaluate_classifiers(X, y, label_encoder)
    
    # 特征重要性分析
    feature_importance_analysis(X_train, y_train, feature_names)
    
    # 保存结果
    with open(r'前期文件\classification_results.txt', 'w', encoding='utf-8') as f:
        f.write("分类结果报告\n")
        f.write("="*60 + "\n\n")
        f.write(f"样本总数: {len(df)}\n")
        f.write(f"标签分布:\n{df['label'].value_counts().to_string()}\n\n")
        f.write("分类器性能:\n\n")
        for name, result in results.items():
            f.write(f"{name}:\n")
            f.write(f"  测试集准确率: {result['accuracy']:.4f}\n")
            f.write(f"  交叉验证准确率: {result['cv_mean']:.4f} ± {result['cv_std']:.4f}\n\n")
    
    print(f"\n结果已保存到: 前期文件\classification_results.txt")

if __name__ == '__main__':
    main()
