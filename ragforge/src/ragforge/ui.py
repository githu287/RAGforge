import streamlit as st
import os
import tempfile

from ragforge.factory import build_runtime

MAX_FILE_SIZE = 50 * 1024 * 1024

ALLOWED_MAGIC_NUMBERS = {
    ".txt": [(b"\xef\xbb\xbf",), (b"\xff\xfe",), (b"\xfe\xff",), (b"",)],
    ".md": [(b"\xef\xbb\xbf",), (b"\xff\xfe",), (b"\xfe\xff",), (b"",)],
    ".pdf": [(b"%PDF-",)],
}


def validate_file(uploaded_file):
    """验证文件类型和大小"""
    if uploaded_file.size > MAX_FILE_SIZE:
        return False, f"文件大小超过限制（最大 {MAX_FILE_SIZE // 1024 // 1024}MB）"
    filename = uploaded_file.name.lower()
    ext = os.path.splitext(filename)[1]
    if ext not in ALLOWED_MAGIC_NUMBERS:
        return False, f"不支持的文件类型: {ext}"
    content = uploaded_file.getvalue()
    for magic in ALLOWED_MAGIC_NUMBERS[ext]:
        if content.startswith(magic):
            return True, ""
    return False, "文件内容与扩展名不匹配"


def init_runtime():
    """初始化 RAG 运行时"""
    return build_runtime()


def main():
    """Streamlit 主界面"""
    st.set_page_config(page_title="RAGForge", page_icon="🔍", layout="wide")

    runtime = init_runtime()

    tab1, tab2 = st.tabs(["上传文档", "智能问答"])

    with tab1:
        uploaded_files = st.file_uploader("上传文件", type=["txt", "md", "pdf"], accept_multiple_files=True, label_visibility="hidden")
        if uploaded_files:
            if st.button("开始导入"):
                for uploaded_file in uploaded_files:
                    valid, error_msg = validate_file(uploaded_file)
                    if not valid:
                        st.error(f"{uploaded_file.name}: {error_msg}")
                        continue
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as f:
                        f.write(uploaded_file.getvalue())
                        temp_path = f.name
                    try:
                        runtime.ingestion.ingest(temp_path)
                        st.success(f"{uploaded_file.name} 导入成功")
                    except Exception as e:
                        st.error(f"{uploaded_file.name} 导入失败: {str(e)}")
                    finally:
                        os.unlink(temp_path)

    with tab2:
        question = st.chat_input("请输入问题...")
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("检索中..."):
                    try:
                        result = runtime.qa.ask("default", question)
                        st.markdown(result.answer)
                    except Exception as e:
                        st.error(f"回答失败: {str(e)}")


if __name__ == "__main__":
    main()
