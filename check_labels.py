from xlsxReader import read_xlsx

file_path = r'前期文件\331.xlsx'
df = read_xlsx(file_path)

if df is not None:
    print("ID列的所有值:")
    print(df['id'].tolist())
    
    print("\nID前缀分析:")
    df['label'] = df['id'].apply(lambda x: x[:4] if len(x) >= 4 else x)
    print(df['label'].value_counts())
