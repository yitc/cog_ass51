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
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif,
    RFE, SelectFromModel, VarianceThreshold
)
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def extract_labels(df):
    """从ID中提取标签"""
    df['label'] = df['id'].apply(lambda x: x[:4] if len(x) >= 4 else x)
    return df

def prepare_features(df):
    """准备特征数据"""
    feature_cols = [col for col in df.columns if col not in ['id', 'label']]
    X = df[feature_cols].values
    y = df['label'].values
    X = np.nan_to_num(X, nan=0)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    return X, y_encoded, feature_cols, le

def variance_threshold_selection(X, feature_names, threshold=0.01):
    """方差阈值特征选择"""
    print("\n" + "="*60)
    print("方差阈值特征选择")
    print("="*60)
    
    selector = VarianceThreshold(threshold=threshold)
    X_selected = selector.fit_transform(X)
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    
    print(f"原始特征数: {X.shape[1]}")
    print(f"选择后特征数: {len(selected_features)}")
    print(f"移除特征数: {X.shape[1] - len(selected_features)}")
    
    return X_selected, selected_features, selected_indices

def univariate_feature_selection(X, y, feature_names, k=30):
    """单变量特征选择"""
    print("\n" + "="*60)
    print("单变量特征选择 (F检验)")
    print("="*60)
    
    # F检验
    selector_f = SelectKBest(f_classif, k=k)
    X_selected_f = selector_f.fit_transform(X, y)
    selected_indices_f = selector_f.get_support(indices=True)
    selected_features_f = [feature_names[i] for i in selected_indices_f]
    
    # 互信息
    selector_mi = SelectKBest(mutual_info_classif, k=k)
    X_selected_mi = selector_mi.fit_transform(X, y)
    selected_indices_mi = selector_mi.get_support(indices=True)
    selected_features_mi = [feature_names[i] for i in selected_indices_mi]
    
    print(f"F检验选择的前{k}个特征:")
    for i, feat in enumerate(selected_features_f[:10], 1):
        print(f"  {i}. {feat}")
    
    print(f"\n互信息选择的前{k}个特征:")
    for i, feat in enumerate(selected_features_mi[:10], 1):
        print(f"  {i}. {feat}")
    
    return {
        'f_test': (X_selected_f, selected_features_f, selected_indices_f),
        'mutual_info': (X_selected_mi, selected_features_mi, selected_indices_mi)
    }

def rfe_feature_selection(X, y, feature_names, n_features=30):
    """递归特征消除"""
    print("\n" + "="*60)
    print("递归特征消除 (RFE)")
    print("="*60)
    
    estimator = RandomForestClassifier(n_estimators=50, random_state=42)
    selector = RFE(estimator, n_features_to_select=n_features, step=1)
    X_selected = selector.fit_transform(X, y)
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    
    print(f"选择的前{n_features}个特征:")
    for i, feat in enumerate(selected_features[:10], 1):
        print(f"  {i}. {feat}")
    
    # 特征排名
    ranking = selector.ranking_
    ranking_df = pd.DataFrame({
        'feature': feature_names,
        'ranking': ranking
    }).sort_values('ranking')
    
    return X_selected, selected_features, selected_indices, ranking_df

def model_based_selection(X, y, feature_names, threshold='median'):
    """基于模型的特征选择"""
    print("\n" + "="*60)
    print("基于模型的特征选择 (Random Forest)")
    print("="*60)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    selector = SelectFromModel(rf, threshold=threshold)
    X_selected = selector.fit_transform(X, y)
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    
    print(f"选择特征数: {len(selected_features)}")
    print(f"前10个特征:")
    for i, feat in enumerate(selected_features[:10], 1):
        print(f"  {i}. {feat}")
    
    return X_selected, selected_features, selected_indices

def evaluate_with_features(X, y, feature_names, method_name):
    """评估使用选定特征的分类性能"""
    print(f"\n{method_name} - 分类性能评估")
    print("-"*60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42),
        'Naive Bayes': GaussianNB(),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    results = {}
    for name, clf in classifiers.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=cv, scoring='accuracy')
        
        results[name] = {
            'test_accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        print(f"{name}: 测试集准确率={accuracy:.4f}, 交叉验证={cv_scores.mean():.4f}±{cv_scores.std():.4f}")
    
    return results

def compare_feature_selection_methods(X, y, feature_names):
    """比较不同特征选择方法"""
    print("\n" + "="*60)
    print("特征选择方法综合比较")
    print("="*60)
    
    results_summary = []
    
    # 1. 原始特征
    print("\n1. 原始特征 (无特征选择)")
    results_original = evaluate_with_features(X, y, feature_names, "原始特征")
    results_summary.append({
        'method': '原始特征',
        'n_features': X.shape[1],
        'best_cv': max([r['cv_mean'] for r in results_original.values()]),
        'best_test': max([r['test_accuracy'] for r in results_original.values()])
    })
    
    # 2. 方差阈值
    X_var, feat_var, idx_var = variance_threshold_selection(X, feature_names)
    results_var = evaluate_with_features(X_var, y, feat_var, "方差阈值")
    results_summary.append({
        'method': '方差阈值',
        'n_features': X_var.shape[1],
        'best_cv': max([r['cv_mean'] for r in results_var.values()]),
        'best_test': max([r['test_accuracy'] for r in results_var.values()])
    })
    
    # 3. 单变量特征选择 (F检验)
    univariate_results = univariate_feature_selection(X, y, feature_names, k=30)
    X_f, feat_f, idx_f = univariate_results['f_test']
    results_f = evaluate_with_features(X_f, y, feat_f, "F检验")
    results_summary.append({
        'method': 'F检验',
        'n_features': X_f.shape[1],
        'best_cv': max([r['cv_mean'] for r in results_f.values()]),
        'best_test': max([r['test_accuracy'] for r in results_f.values()])
    })
    
    # 4. 递归特征消除
    X_rfe, feat_rfe, idx_rfe, ranking_df = rfe_feature_selection(X, y, feature_names, n_features=30)
    results_rfe = evaluate_with_features(X_rfe, y, feat_rfe, "RFE")
    results_summary.append({
        'method': 'RFE',
        'n_features': X_rfe.shape[1],
        'best_cv': max([r['cv_mean'] for r in results_rfe.values()]),
        'best_test': max([r['test_accuracy'] for r in results_rfe.values()])
    })
    
    # 5. 基于模型的选择
    X_model, feat_model, idx_model = model_based_selection(X, y, feature_names, threshold='median')
    results_model = evaluate_with_features(X_model, y, feat_model, "基于模型")
    results_summary.append({
        'method': '基于模型',
        'n_features': X_model.shape[1],
        'best_cv': max([r['cv_mean'] for r in results_model.values()]),
        'best_test': max([r['test_accuracy'] for r in results_model.values()])
    })
    
    # 汇总比较
    summary_df = pd.DataFrame(results_summary)
    print("\n" + "="*60)
    print("特征选择方法性能汇总")
    print("="*60)
    print(summary_df.to_string(index=False))
    
    return summary_df, ranking_df

def main():
    file_path = r'前期文件\331.xlsx'
    
    df = read_xlsx(file_path)
    if df is None:
        print("读取数据失败")
        return
    
    df = extract_labels(df)
    
    print("\n" + "="*60)
    print("基于特征选择的卒中后认知障碍多模态评估研究")
    print("="*60)
    print(f"\n样本总数: {len(df)}")
    print(f"标签分布:")
    print(df['label'].value_counts())
    
    X, y, feature_names, label_encoder = prepare_features(df)
    print(f"\n原始特征数量: {X.shape[1]}")
    
    # 比较不同特征选择方法
    summary_df, ranking_df = compare_feature_selection_methods(X, y, feature_names)
    
    # 保存结果
    with open(r'前期文件\feature_selection_report.txt', 'w', encoding='utf-8') as f:
        f.write("基于特征选择的卒中后认知障碍多模态评估研究\n")
        f.write("="*60 + "\n\n")
        f.write(f"样本总数: {len(df)}\n")
        f.write(f"原始特征数: {X.shape[1]}\n\n")
        f.write("特征选择方法性能汇总:\n\n")
        f.write(summary_df.to_string(index=False))
        
        f.write("\n\nRFE特征排名:\n\n")
        f.write(ranking_df.head(30).to_string(index=False))
    
    print(f"\n特征选择报告已保存到: 前期文件\feature_selection_report.txt")

if __name__ == '__main__':
    main()
