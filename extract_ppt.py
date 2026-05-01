from pptx import Presentation
import sys

def extract_ppt_text(ppt_path, output_path):
    prs = Presentation(ppt_path)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for slide_num, slide in enumerate(prs.slides, 1):
            f.write(f"\n=== Slide {slide_num} ===\n\n")
            
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    f.write(f"{shape.text}\n\n")
                
                # Handle tables
                if shape.has_table:
                    table = shape.table
                    for row in table.rows:
                        row_text = " | ".join([cell.text.strip() for cell in row.cells])
                        f.write(f"| {row_text} |\n")
                    f.write("\n")

if __name__ == '__main__':
    ppt1 = r'前期文件\11-29.pptx'
    ppt2 = r'前期文件\1215.pptx'
    
    try:
        extract_ppt_text(ppt1, r'前期文件\11-29.txt')
        print(f"提取成功: {ppt1}")
        
        extract_ppt_text(ppt2, r'前期文件\1215.txt')
        print(f"提取成功: {ppt2}")
    except Exception as e:
        print(f"提取失败: {e}")
        sys.exit(1)
