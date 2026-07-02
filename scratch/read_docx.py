import zipfile
import xml.etree.ElementTree as ET
import os

docx_path = r"d:\Documents\Studies\Bachelor\UEL\Sem253\NhaKhoDuLieuVaTichHop_HK3_25_26\Gợi ý thực hiện bài tập lớn.docx"

try:
    with zipfile.ZipFile(docx_path) as docx:
        xml_content = docx.read('word/document.xml')
        root = ET.fromstring(xml_content)
        
        # Word document XML namespace
        namespaces = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        
        text_runs = []
        for paragraph in root.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p'):
            para_text = []
            for run in paragraph.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'):
                if run.text:
                    para_text.append(run.text)
            if para_text:
                text_runs.append("".join(para_text))
            else:
                text_runs.append("")
                
        output_txt = "\n".join(text_runs)
        # Write to a text file first
        with open("docx_content.txt", "w", encoding="utf-8") as f:
            f.write(output_txt)
        print("Saved entire content to docx_content.txt successfully.")
except Exception as e:
    print(f"Error: {e}")
