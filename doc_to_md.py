import sys
from docx import Document

def docx_to_markdown(docx_path, md_path):
    doc = Document(docx_path)
    
    with open(md_path, 'w', encoding='utf-8') as f:
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                f.write('\n')
                continue
            
            # Handle headings
            if para.style.name.startswith('Heading'):
                level = int(para.style.name.replace('Heading ', ''))
                f.write(f"{'#' * level} {text}\n\n")
            else:
                f.write(f"{text}\n\n")
        
        # Handle tables
        for table in doc.tables:
            for row in table.rows:
                row_text = ' | '.join([cell.text.strip() for cell in row.cells])
                f.write(f"| {row_text} |\n")
            f.write('\n')

if __name__ == '__main__':
    docx_file = r'前期文件\开题报告.docx'
    md_file = r'前期文件\开题报告.md'
    
    try:
        docx_to_markdown(docx_file, md_file)
        print(f"转换成功: {md_file}")
    except Exception as e:
        print(f"转换失败: {e}")
        sys.exit(1)
