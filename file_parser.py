"""文件解析服务 - 支持多种文件格式和去重"""

import hashlib
import os
import threading
from typing import Optional, Tuple
import config_data as config


class FileParser:
    """文件解析器类，支持多种格式"""

    SUPPORTED_EXTENSIONS = ['.txt', '.pdf', '.docx', '.md', '.json']
    _md5_lock = threading.RLock()

    @staticmethod
    def get_extension(file_name: str) -> str:
        """获取文件扩展名"""
        _, ext = os.path.splitext(file_name)
        return ext.lower()

    @staticmethod
    def is_supported(file_name: str) -> bool:
        """检查文件是否支持"""
        ext = FileParser.get_extension(file_name)
        return ext in FileParser.SUPPORTED_EXTENSIONS

    @staticmethod
    def calculate_md5(content: bytes) -> str:
        """计算文件内容的MD5"""
        return hashlib.md5(content).hexdigest()

    @staticmethod
    def check_duplicate(content: bytes) -> Tuple[bool, str]:
        """
        检查内容是否重复
        返回: (是否重复, MD5值)
        """
        md5_hex = FileParser.calculate_md5(content)

        with FileParser._md5_lock:
            if not os.path.exists(config.md5_path):
                # 创建空的MD5文件
                os.makedirs(os.path.dirname(config.md5_path), exist_ok=True)
                with open(config.md5_path, 'w', encoding='utf-8') as f:
                    pass
                return False, md5_hex

            # 读取已有MD5
            with open(config.md5_path, 'r', encoding='utf-8') as f:
                existing_md5s = {line.strip() for line in f if line.strip()}

        return md5_hex in existing_md5s, md5_hex

    @staticmethod
    def save_md5(md5_hex: str):
        """保存MD5到去重文件"""
        FileParser.reserve_md5(md5_hex)

    @staticmethod
    def reserve_md5(md5_hex: str) -> bool:
        """Atomically reserve an MD5 value. Returns False if it already exists."""
        with FileParser._md5_lock:
            os.makedirs(os.path.dirname(config.md5_path), exist_ok=True)
            if not os.path.exists(config.md5_path):
                with open(config.md5_path, 'w', encoding='utf-8') as f:
                    pass
            with open(config.md5_path, 'r', encoding='utf-8') as f:
                existing_md5s = {line.strip() for line in f if line.strip()}
            if md5_hex in existing_md5s:
                return False
            with open(config.md5_path, 'a', encoding='utf-8') as f:
                f.write(md5_hex + '\n')
            return True

    @staticmethod
    def parse(file_content: bytes, file_name: str) -> Optional[str]:
        """解析文件内容，同时检查是否支持"""
        if not FileParser.is_supported(file_name):
            return None

        ext = FileParser.get_extension(file_name)

        try:
            if ext == '.txt':
                return FileParser._parse_txt(file_content)
            elif ext == '.pdf':
                return FileParser._parse_pdf(file_content)
            elif ext == '.docx':
                return FileParser._parse_docx(file_content)
            elif ext == '.md':
                return FileParser._parse_md(file_content)
            elif ext == '.json':
                return FileParser._parse_json(file_content)
            else:
                return None
        except Exception as e:
            raise ValueError(f"解析文件失败: {str(e)}")

    @staticmethod
    def parse_and_check(content: bytes, file_name: str) -> Tuple[Optional[str], bool, str]:
        """
        解析文件并检查重复
        返回: (解析内容, 是否重复, MD5值)
        """
        # 解析内容
        text = FileParser.parse(content, file_name)
        if text is None:
            return None, False, ""

        # 检查重复（基于原始文件内容）
        is_duplicate, md5_hex = FileParser.check_duplicate(content)

        return text, is_duplicate, md5_hex

    @staticmethod
    def _parse_txt(content: bytes) -> str:
        """解析TXT文件"""
        return content.decode('utf-8', errors='replace')

    @staticmethod
    def _parse_pdf(content: bytes) -> str:
        """解析PDF文件"""
        from io import BytesIO
        from pypdf import PdfReader

        pdf_reader = PdfReader(BytesIO(content))
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n\n"
        return text.strip()

    @staticmethod
    def _parse_docx(content: bytes) -> str:
        """解析Word文档"""
        from io import BytesIO
        from docx import Document

        doc = Document(BytesIO(content))
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text.strip()

    @staticmethod
    def _parse_md(content: bytes) -> str:
        """解析Markdown文件"""
        return content.decode('utf-8', errors='replace')

    @staticmethod
    def _parse_json(content: bytes) -> str:
        """解析JSON文件"""
        import json
        data = json.loads(content.decode('utf-8'))
        return json.dumps(data, ensure_ascii=False, indent=2)

    @staticmethod
    def clear_all_md5():
        """清空所有MD5记录"""
        with FileParser._md5_lock:
            if os.path.exists(config.md5_path):
                with open(config.md5_path, 'w', encoding='utf-8') as f:
                    pass

    @staticmethod
    def remove_md5_values(md5_values):
        """Remove one or more MD5 values from the duplicate-upload registry."""
        values = {str(value).strip() for value in md5_values if str(value).strip()}
        if not values:
            return
        with FileParser._md5_lock:
            if not os.path.exists(config.md5_path):
                return
            with open(config.md5_path, 'r', encoding='utf-8') as f:
                existing_md5s = [line.strip() for line in f if line.strip()]
            remaining = [value for value in existing_md5s if value not in values]
            with open(config.md5_path, 'w', encoding='utf-8') as f:
                for value in remaining:
                    f.write(value + '\n')


# 测试函数
def test_parser():
    """测试文件解析器"""
    # 清理测试数据
    FileParser.clear_all_md5()

    # 测试TXT
    txt_content = "Hello World\n这是一个测试".encode('utf-8')

    # 测试去重检查
    text, is_dup, md5 = FileParser.parse_and_check(txt_content, "test.txt")
    print(f"首次上传 - 重复: {is_dup}, MD5: {md5[:8]}...")
    print(f"内容: {text[:50]}...")

    # 再次检查（应该重复）
    text2, is_dup2, md52 = FileParser.parse_and_check(txt_content, "test.txt")
    print(f"重复上传 - 重复: {is_dup2}")

    # 测试支持的扩展名
    assert FileParser.is_supported("test.txt") == True
    assert FileParser.is_supported("test.pdf") == True
    assert FileParser.is_supported("test.docx") == True
    assert FileParser.is_supported("test.md") == True
    assert FileParser.is_supported("test.json") == True
    assert FileParser.is_supported("test.exe") == False

    # 清理
    FileParser.clear_all_md5()

    print("所有测试通过!")


if __name__ == "__main__":
    test_parser()
