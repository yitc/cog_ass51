import pandas as pd
import sys

def read_xlsx(file_path, sheet_name=None):
    """
    读取Excel文件
    
    Args:
        file_path: Excel文件路径
        sheet_name: 工作表名称，如果为None则读取第一个工作表
    
    Returns:
        DataFrame: 包含数据的DataFrame
    """
    try:
        if sheet_name:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
        else:
            df = pd.read_excel(file_path)
        return df
    except Exception as e:
        print(f"读取Excel文件失败: {e}")
        return None

def get_sheet_names(file_path):
    """
    获取Excel文件中所有工作表的名称
    
    Args:
        file_path: Excel文件路径
    
    Returns:
        list: 工作表名称列表
    """
    try:
        xls = pd.ExcelFile(file_path)
        return xls.sheet_names
    except Exception as e:
        print(f"获取工作表名称失败: {e}")
        return []

def print_dataframe_info(df):
    """
    打印DataFrame的基本信息
    
    Args:
        df: DataFrame对象
    """
    if df is None:
        print("DataFrame为空")
        return
    
    print("\n=== 数据基本信息 ===")
    print(f"行数: {len(df)}")
    print(f"列数: {len(df.columns)}")
    print(f"\n列名: {list(df.columns)}")
    print(f"\n数据类型:")
    print(df.dtypes)
    print(f"\n前5行数据:")
    print(df.head())
    print(f"\n数据统计:")
    print(df.describe())

if __name__ == '__main__':
    file_path = r'前期文件\331.xlsx'
    
    # 获取所有工作表名称
    sheet_names = get_sheet_names(file_path)
    if sheet_names:
        print(f"工作表列表: {sheet_names}")
    
    # 读取第一个工作表
    df = read_xlsx(file_path)
    if df is not None:
        print_dataframe_info(df)
